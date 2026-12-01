from ast import literal_eval
import importlib

try:
    importlib.import_module("rdkit.Chem")  # Load RDKit before Torch native libraries.
except ModuleNotFoundError:
    pass
import copy
import hashlib
import math
from shared_training.molecular import utils
import argparse
import os
import sys
import wandb
from data.loaders.molecular.metadata import get_dataset_info
from os.path import join
from data.loaders.molecular import dataset
from backbones.molecular.diffusion.config import normalize_diffusion_args
from backbones.molecular.model import get_optim, get_model
from backbones.molecular.diffusion.utils import assert_correctly_masked
from backbones.molecular.diffusion import utils as flow_utils
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import time
import pickle
from shared_training.molecular.context import prepare_context, compute_mean_mad
from shared_training.molecular.loops import analyze_and_save, test, train_epoch

parser = argparse.ArgumentParser(description="E3Diffusion")
parser.add_argument("--exp_name", type=str, default="debug_10")
parser.add_argument(
    "--model",
    type=str,
    default="egnn_dynamics",
    choices=["egnn_dynamics", "jodo_joint_dgt"],
    help="EDM EGNN or upstream JODO joint DGT",
)
parser.add_argument(
    "--jodo_heads",
    type=int,
    default=16,
    help="attention heads in the upstream JODO DGT",
)
parser.add_argument(
    "--jodo_edge_nf",
    type=int,
    default=None,
    help="JODO edge width; fixed by upstream to nf/4",
)
parser.add_argument(
    "--jodo_distance_nf",
    type=int,
    default=None,
    help="distance width; defaults to nf/4 minus one",
)
parser.add_argument(
    "--jodo_dropout",
    type=float,
    default=0.1,
    help="dropout probability in JODO relational-attention/FFN blocks",
)
parser.add_argument(
    "--jodo_mlp_ratio",
    type=int,
    default=2,
    help="hidden expansion ratio in JODO node/edge feed-forward blocks",
)
parser.add_argument(
    "--jodo_spatial_cutoff",
    type=float,
    default=3.0,
    help="squared-distance threshold for JODO self-conditioning structural adjacency",
)
parser.add_argument(
    "--jodo_frame_fully_connected",
    type=literal_eval,
    default=True,
    help=(
        "keep every atom-frame and frame-frame edge active in all JODO "
        "structural attention heads, independently of the spatial cutoff"
    ),
)
parser.add_argument(
    "--jodo_edge_loss_weight",
    type=float,
    default=0.1,
    help="weight of the JODO chemical-edge data-prediction loss",
)
parser.add_argument(
    "--jodo_edge_norm",
    type=float,
    default=1.0,
    help="JODO centered EdgeCom normalization factor",
)
parser.add_argument(
    "--jodo_reduce_mean",
    type=literal_eval,
    help="average joint JoDo losses over nodes/pairs; original GEOM uses False",
    default=False,
)
parser.add_argument(
    "--jodo_noise_align",
    type=literal_eval,
    default=True,
    help="proper-rotation Kabsch-align the clean coordinate target to z_t, matching original JoDo diffusion",
)
parser.add_argument(
    "--jodo_self_condition",
    type=literal_eval,
    default=True,
    help="use original JoDo clean-data self-conditioning",
)
parser.add_argument(
    "--jodo_frame_coordinate_only",
    type=literal_eval,
    default=False,
    help=(
        "condition coordinate predictions on Haar frame nodes while predicting "
        "atom fields and chemical bonds from a physical-only pass through the "
        "same JODO backbone"
    ),
)
parser.add_argument(
    "--jodo_training_time_eps",
    type=float,
    default=1e-05,
    help="lower time bound for original JoDo cosine-VP training",
)
parser.add_argument(
    "--jodo_sampling_time_eps",
    type=float,
    default=0.001,
    help="last positive time in original JoDo ancestral sampling",
)
parser.add_argument(
    "--probabilistic_model",
    type=str,
    default="edm_diffusion",
    choices=["edm_diffusion", "jodo_diffusion"],
    help="EDM or JODO diffusion",
)
parser.add_argument("--diffusion_steps", type=int, default=1000)
parser.add_argument(
    "--diffusion_noise_schedule",
    type=str,
    default="polynomial_2",
    help="learned, cosine",
)
parser.add_argument("--diffusion_noise_precision", type=float, default=1e-05)
parser.add_argument("--diffusion_loss_type", type=str, default="l2", help="vlb, l2")
parser.add_argument(
    "--chiral_prior_fold",
    action="store_true",
    default=None,
    help="optional inference-prior diagnostic for original Gaussian EDM",
)
parser.add_argument(
    "--no_chiral_prior_fold",
    action="store_false",
    dest="chiral_prior_fold",
    help="disable coordinate-only prior fold for a Gaussian-prior ablation",
)
parser.add_argument(
    "--prior",
    default="gaussian",
    choices=["gaussian", "haar_frame", "o3_frame"],
    help="Gaussian physical prior, fixed Haar SO(3) frame, or O(3) frame ablation",
)
parser.add_argument(
    "--frame_scale", type=float, default=2.0, help="radius of the ordered virtual frame"
)
parser.add_argument(
    "--frame_conditioning", choices=["haar", "lhf_gen"], default="haar",
    help="Independent Haar or a frame learned from the clean molecule",
)
parser.add_argument("--frame_hidden", type=int, default=64)
parser.add_argument('--frame_encoder', choices=['mlp', 'multichannel_egnn'], default='mlp')
parser.add_argument('--frame_encoder_layers', type=int, default=5)
parser.add_argument('--frame_vector_channels', type=int, default=8)
parser.add_argument("--frame_regularization_weight", type=float, default=0.0)
parser.add_argument('--frame_fallback_mode', choices=['none', 'atom_triplet', 'largest_vector', 'haar'],
                    default=None, help='Explicit clean LHF fallback policy; overrides legacy no_frame_fallback')
parser.add_argument('--no_frame_fallback', action='store_true', default=True,
                    help='clean LHF (default): retain epsilon-clamped Gram-Schmidt even on degenerate inputs; never replace the learned frame')
parser.add_argument(
    "--frame_atom_noise_scale",
    type=float,
    default=1.0,
    help="physical Gaussian standard deviation; diffusion requires 1",
)
parser.add_argument(
    "--rotate_coordinates_by_frame",
    action="store_true",
    default=None,
    help="express molecular coordinates in the sampled Haar frame",
)
parser.add_argument(
    "--no_rotate_coordinates_by_frame",
    action="store_false",
    dest="rotate_coordinates_by_frame",
    help="append the frame without rotating physical coordinates",
)
parser.add_argument(
    "--no_validation_generation",
    action="store_true",
    help="skip additional per-batch FMG chirality sampling during validation",
)
parser.add_argument("--n_epochs", type=int, default=200)
parser.add_argument(
    "--max_train_steps",
    type=int,
    default=0,
    help="stop after this many optimizer updates; 0 uses --n_epochs only",
)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument(
    "--num_train",
    type=int,
    default=-1,
    help="number of prepared training examples to use; -1 uses all",
)
parser.add_argument(
    "--num_valid",
    type=int,
    default=-1,
    help="number of prepared validation examples to use; -1 uses all",
)
parser.add_argument(
    "--num_test",
    type=int,
    default=-1,
    help="number of prepared test examples to use; -1 uses all",
)
parser.add_argument("--lr", type=float, default=0.0002)
parser.add_argument(
    "--lr_warmup_steps",
    type=int,
    default=0,
    help="linearly warm the optimizer learning rate over this many steps",
)
parser.add_argument(
    "--lr_plateau_patience_epochs",
    type=int,
    default=0,
    help="reduce LR after this many plateaued epochs; 0 disables scheduling",
)
parser.add_argument(
    "--lr_plateau_factor",
    type=float,
    default=0.5,
    help="multiplicative LR reduction applied on a validation-loss plateau",
)
parser.add_argument(
    "--lr_plateau_min_lr",
    type=float,
    default=0.0,
    help="minimum LR for validation-loss plateau scheduling",
)
parser.add_argument(
    "--seed", type=int, default=42, help="seed for Python, NumPy, PyTorch, and CUDA"
)
parser.add_argument(
    "--loader_seed", type=int, default=None, help="DataLoader seed (defaults to --seed)"
)
parser.add_argument(
    "--deterministic",
    action="store_true",
    default=False,
    help="use deterministic kernels and full FP32",
)
parser.add_argument(
    "--no_deterministic",
    action="store_false",
    dest="deterministic",
    help="allow faster nondeterministic CUDA kernels",
)
parser.add_argument(
    "--deterministic_warn_only",
    action="store_true",
    default=True,
    help="warn instead of failing if an op has no deterministic implementation",
)
parser.add_argument(
    "--strict_deterministic",
    action="store_false",
    dest="deterministic_warn_only",
    help="fail if an op has no deterministic implementation",
)
parser.add_argument("--brute_force", type=literal_eval, default=False, help="True | False")
parser.add_argument("--actnorm", type=literal_eval, default=True, help="True | False")
parser.add_argument(
    "--break_train_epoch", type=literal_eval, default=False, help="True | False"
)
parser.add_argument("--dp", type=literal_eval, default=True, help="True | False")
parser.add_argument(
    "--ddp",
    action="store_true",
    help="use one torchrun process per GPU with DistributedDataParallel",
)
parser.add_argument("--condition_time", type=literal_eval, default=True, help="True | False")
parser.add_argument("--clip_grad", type=literal_eval, default=True, help="True | False")
parser.add_argument(
    "--grad_clip_norm",
    type=float,
    default=None,
    help="optional fixed global gradient-norm cap for direct models",
)
parser.add_argument(
    "--adaptive_grad_clip_max",
    type=float,
    default=None,
    help="optional hard ceiling on the adaptive recent-gradient cap",
)
parser.add_argument(
    "--disable_grad_clip_log",
    action="store_true",
    help="suppress per-step adaptive gradient-clipping messages",
)
parser.add_argument("--trace", type=str, default="hutch", help="hutch | exact")
parser.add_argument("--n_layers", type=int, default=6, help="number of layers")
parser.add_argument("--inv_sublayers", type=int, default=1, help="number of layers")
parser.add_argument("--nf", type=int, default=128, help="number of layers")
parser.add_argument("--tanh", type=literal_eval, default=True, help="use tanh in the coord_mlp")
parser.add_argument(
    "--attention", type=literal_eval, default=True, help="use attention in the EGNN"
)
parser.add_argument(
    "--reflection_equiv",
    type=literal_eval,
    default=True,
    help=(
        "True uses the original E(3)-equivariant EGNN; False adds the "
        "DiffSBDD cross-product coordinate term for reflection-sensitive "
        "SE(3) equivariance"
    ),
)
parser.add_argument(
    "--norm_constant", type=float, default=1, help="diff/(|diff| + norm_constant)"
)
parser.add_argument(
    "--sin_embedding",
    type=literal_eval,
    default=False,
    help="whether using or not the sin embedding",
)
parser.add_argument("--ode_regularization", type=float, default=0.001)
parser.add_argument(
    "--dataset",
    type=str,
    default="qm9",
    choices=["qm9", "qm9_jodo", "geom", "geom_jodo"],
)
parser.add_argument(
    "--datadir",
    type=str,
    default="qm9/temp",
    help="dataset directory (for GEOM/CMCDS-Imb, the directory containing the processed coordinate NPY)",
)
parser.add_argument(
    "--filter_n_atoms",
    type=int,
    default=None,
    help="When set to an integer value, QM9 will only contain molecules of that amount of atoms",
)
parser.add_argument(
    "--filter_molecule_size",
    type=int,
    default=None,
    help="for GEOM, keep only molecules at or below this size",
)
parser.add_argument(
    "--sequential",
    action="store_true",
    help="for GEOM, batch equal-size molecules sequentially to reduce padding and memory use",
)
parser.add_argument(
    "--dequantization",
    type=str,
    default="argmax_variational",
    help="uniform | variational | argmax_variational | deterministic",
)
parser.add_argument("--n_report_steps", type=int, default=1)
parser.add_argument(
    "--report_epochs",
    type=int,
    default=1,
    help="console/W&B training log interval in epochs",
)
parser.add_argument("--wandb_usr", type=str)
parser.add_argument("--no_wandb", action="store_true", help="Disable wandb")
parser.add_argument(
    "--online",
    type=bool,
    default=True,
    help="True = wandb online -- False = wandb offline",
)
parser.add_argument(
    "--no-cuda", action="store_true", default=False, help="enables CUDA training"
)
parser.add_argument(
    "--device",
    choices=["cpu", "cuda", "mps"],
    default=None,
    help="explicit training device; when omitted, retain legacy CUDA/CPU auto-selection",
)
parser.add_argument(
    "--amp",
    action="store_true",
    help="use BF16 autocast on CUDA (recommended for L40S)",
)
parser.add_argument(
    "--tf32", action="store_true", help="enable TF32 for float32 matrix operations"
)
parser.add_argument(
    "--fused_optimizer",
    action="store_true",
    help="use fused AdamW on CUDA when available",
)
parser.add_argument("--save_model", type=literal_eval, default=True, help="save model")
parser.add_argument(
    "--checkpoint_metric",
    choices=["auto", "val_loss", "atom_stability"],
    default="auto",
    help="best-checkpoint criterion; auto uses validation loss unless --skip_eval_loss is set. Atom stability is evaluated at the --test_epochs cadence",
)
parser.add_argument("--generate_epochs", type=int, default=1, help="save model")
parser.add_argument(
    "--num_workers", type=int, default=0, help="Number of worker for the dataloader"
)
parser.add_argument("--test_epochs", type=int, default=10)
parser.add_argument(
    "--skip_eval_loss",
    action="store_true",
    help="skip held-out validation and test loss passes; generated-set validation still runs at the --test_epochs cadence",
)
parser.add_argument(
    "--max_eval_batches",
    type=int,
    default=0,
    help="maximum held-out batches per validation/test pass; 0 evaluates the full split",
)
parser.add_argument(
    "--data_augmentation", type=literal_eval, default=False, help="use attention in the EGNN"
)
parser.add_argument(
    "--conditioning",
    nargs="+",
    default=[],
    help="arguments : homo | lumo | alpha | gap | mu | Cv",
)
parser.add_argument("--resume", type=str, default=None, help="")
parser.add_argument("--start_epoch", type=int, default=0, help="")
parser.add_argument(
    "--ema_decay",
    type=float,
    default=0.999,
    help="Amount of EMA decay, 0 means off. A reasonable value is 0.999.",
)
parser.add_argument(
    "--ema_save_epochs",
    type=int,
    default=5,
    help="unconditionally save an epoch-numbered EMA checkpoint at this cadence; 0 disables periodic EMA snapshots",
)
parser.add_argument(
    "--checkpoint_save_epochs",
    type=int,
    default=0,
    help="unconditionally save a resumable epoch-numbered checkpoint bundle (optimizer, model, EMA, scheduler, and arguments) at this cadence; 0 disables periodic full checkpoints",
)
parser.add_argument("--augment_noise", type=float, default=0)
parser.add_argument(
    "--n_stability_samples",
    type=int,
    default=500,
    help="number of generated samples for stability, evaluation",
)
parser.add_argument(
    "--gradient_accumulation_steps",
    type=int,
    default=1,
    help="number of micro-batches to average before each optimizer and EMA update",
)
parser.add_argument(
    "--stability_batch_size",
    type=int,
    default=100,
    help="sampling batch size for periodic generated-set validation",
)
parser.add_argument(
    "--normalize_factors",
    type=literal_eval,
    default=[1, 4, 1],
    help="normalize factors for [x, categorical, integer]",
)
parser.add_argument("--remove_h", action="store_true")
parser.add_argument(
    "--include_charges", type=literal_eval, default=True, help="include atom charge or not"
)
parser.add_argument(
    "--visualize_every_batch",
    type=int,
    default=100000000.0,
    help="Can be used to visualize multiple times per epoch",
)
parser.add_argument(
    "--no_train_visualization",
    action="store_true",
    help="skip sampling chains/XYZ visualizations during training evaluations",
)
parser.add_argument(
    "--normalization_factor",
    type=float,
    default=1,
    help="Normalize the sum aggregation of EGNN",
)
parser.add_argument(
    "--aggregation_method", type=str, default="sum", help='"sum" or "mean"'
)
args = parser.parse_args()
torchrun_world_size = int(os.environ.get("WORLD_SIZE", "1"))
args.ddp = bool(args.ddp or torchrun_world_size > 1)
if args.ddp:
    if args.no_cuda or not torch.cuda.is_available():
        raise RuntimeError("DDP requires CUDA")
    if args.device not in {None, "cuda"}:
        raise ValueError("DDP requires --device cuda or no --device override")
    if torchrun_world_size < 2:
        raise RuntimeError(
            "--ddp must be launched through torchrun with at least 2 workers"
        )
    dist.init_process_group(backend="nccl")
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()
    torch.cuda.set_device(args.local_rank)
else:
    args.local_rank = 0
    args.rank = 0
    args.world_size = 1
args.is_main_process = args.rank == 0
args.global_batch_size = args.batch_size * args.world_size
args.effective_batch_size = args.global_batch_size * args.gradient_accumulation_steps

if args.ddp:
    args.cuda = True
    device = torch.device("cuda", args.local_rank)
elif args.device is None:
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if args.cuda else "cpu")
else:
    if args.no_cuda and args.device == "cuda":
        raise ValueError("--no-cuda conflicts with --device cuda")
    if args.device == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    if args.device == "mps" and (
        not (torch.backends.mps.is_built() and torch.backends.mps.is_available())
    ):
        raise RuntimeError("--device mps requested, but Apple MPS is unavailable")
    device = torch.device(args.device)
    args.cuda = device.type == "cuda"
args.device = str(device)
dtype = torch.float32
if args.resume is not None:
    exp_name = args.exp_name
    explicit_start_epoch = "--start_epoch" in sys.argv
    start_epoch = args.start_epoch
    resume = args.resume
    wandb_usr = args.wandb_usr
    normalization_factor = args.normalization_factor
    aggregation_method = args.aggregation_method
    chiral_prior_fold = args.chiral_prior_fold
    resume_cli_overrides = {
        dest: getattr(args, dest)
        for flag, dest in (
            ("--n_epochs", "n_epochs"),
            ("--datadir", "datadir"),
            ("--no_wandb", "no_wandb"),
            ("--num_workers", "num_workers"),
            ("--test_epochs", "test_epochs"),
            ("--n_stability_samples", "n_stability_samples"),
            ("--stability_batch_size", "stability_batch_size"),
            ("--max_eval_batches", "max_eval_batches"),
            ("--skip_eval_loss", "skip_eval_loss"),
            ("--checkpoint_metric", "checkpoint_metric"),
            ("--gradient_accumulation_steps", "gradient_accumulation_steps"),
            ("--ema_save_epochs", "ema_save_epochs"),
            ("--checkpoint_save_epochs", "checkpoint_save_epochs"),
        )
        if flag in sys.argv
    }
    distributed_runtime = {
        name: getattr(args, name)
        for name in (
            "ddp",
            "local_rank",
            "rank",
            "world_size",
            "is_main_process",
            "global_batch_size",
            "device",
            "cuda",
        )
    }
    with open(join(args.resume, "args.pickle"), "rb") as f:
        args = pickle.load(f)
    args.resume = resume
    args.break_train_epoch = False
    args.exp_name = exp_name
    args.start_epoch = (
        start_epoch
        if explicit_start_epoch
        else int(getattr(args, "current_epoch", start_epoch))
    )
    args.wandb_usr = wandb_usr
    for name, value in resume_cli_overrides.items():
        setattr(args, name, value)
    if not hasattr(args, "ema_save_epochs"):
        args.ema_save_epochs = 5
    if not hasattr(args, "checkpoint_save_epochs"):
        args.checkpoint_save_epochs = 0
    for name, value in distributed_runtime.items():
        setattr(args, name, value)
    if chiral_prior_fold is not None or not hasattr(args, "chiral_prior_fold"):
        args.chiral_prior_fold = chiral_prior_fold
    if not hasattr(args, "normalization_factor"):
        args.normalization_factor = normalization_factor
    if not hasattr(args, "aggregation_method"):
        args.aggregation_method = aggregation_method
    print(args)
args.global_batch_size = args.batch_size * args.world_size
if not hasattr(args, "gradient_accumulation_steps"):
    args.gradient_accumulation_steps = 1
if not hasattr(args, "skip_eval_loss"):
    args.skip_eval_loss = False
args.effective_batch_size = args.global_batch_size * args.gradient_accumulation_steps
normalize_diffusion_args(args)
dataset_info = get_dataset_info(args.dataset, args.remove_h)
atom_encoder = dataset_info["atom_encoder"]
atom_decoder = dataset_info["atom_decoder"]
if getattr(args, "report_epochs", 1) < 1:
    raise ValueError("--report_epochs must be positive")
if getattr(args, "gradient_accumulation_steps", 1) < 1:
    raise ValueError("--gradient_accumulation_steps must be positive")
if getattr(args, "max_train_steps", 0) < 0:
    raise ValueError("--max_train_steps must be non-negative")
if getattr(args, "lr_warmup_steps", 0) < 0:
    raise ValueError("--lr_warmup_steps must be non-negative")
if getattr(args, "grad_clip_norm", None) is not None and args.grad_clip_norm <= 0:
    raise ValueError("--grad_clip_norm must be positive when provided")
if (
    getattr(args, "adaptive_grad_clip_max", None) is not None
    and args.adaptive_grad_clip_max <= 0
):
    raise ValueError("--adaptive_grad_clip_max must be positive when provided")
if getattr(args, "model", None) in {"jodo_joint_dgt"}:
    jodo_model_name = args.model
    if args.probabilistic_model not in {"jodo_diffusion"}:
        raise ValueError(f"--model {jodo_model_name} requires jodo_diffusion")
    if (
        args.probabilistic_model == "jodo_diffusion"
        and jodo_model_name != "jodo_joint_dgt"
    ):
        raise ValueError(
            "--probabilistic_model jodo_diffusion requires --model jodo_joint_dgt"
        )
    allowed_jodo_priors = (
        {"gaussian", "haar_frame", "o3_frame"}
        if jodo_model_name == "jodo_joint_dgt"
        else {"haar_frame", "o3_frame"}
    )
    if getattr(args, "prior", None) not in allowed_jodo_priors:
        raise ValueError(
            f"--model {jodo_model_name} requires --prior in {sorted(allowed_jodo_priors)}"
        )
    if getattr(args, "jodo_heads", 16) < 1 or args.nf % args.jodo_heads:
        raise ValueError("--jodo_heads must be positive and divide --nf")
    if getattr(args, "jodo_edge_nf", None) is not None and args.jodo_edge_nf < 1:
        raise ValueError("--jodo_edge_nf must be positive when provided")
    if args.jodo_distance_nf is not None and args.jodo_distance_nf < 1:
        raise ValueError("--jodo_distance_nf must be positive")
    if not 0 <= getattr(args, "jodo_dropout", 0.1) < 1:
        raise ValueError("--jodo_dropout must lie in [0, 1)")
    if getattr(args, "jodo_mlp_ratio", 2) < 1:
        raise ValueError("--jodo_mlp_ratio must be positive")
    if getattr(args, "jodo_spatial_cutoff", 3.0) <= 0:
        raise ValueError("--jodo_spatial_cutoff must be positive")
    if getattr(args, "jodo_edge_loss_weight", 0.1) < 0:
        raise ValueError("--jodo_edge_loss_weight must be non-negative")
    if getattr(args, "jodo_edge_norm", 1.0) <= 0:
        raise ValueError("--jodo_edge_norm must be positive")
    if getattr(args, "jodo_frame_coordinate_only", False) and args.prior == "gaussian":
        raise ValueError(
            "--jodo_frame_coordinate_only requires a Haar or O(3) frame prior"
        )
    if jodo_model_name == "jodo_joint_dgt" and (not args.include_charges):
        raise ValueError(
            "--model jodo_joint_dgt follows JODO and requires formal charges"
        )
if args.probabilistic_model == "jodo_diffusion":
    if getattr(args, "prior", None) not in {"gaussian", "haar_frame", "o3_frame"}:
        raise ValueError("jodo_diffusion requires a Gaussian or frame prior")
    if getattr(args, "diffusion_noise_schedule", "cosine") != "cosine":
        raise ValueError(
            "jodo_diffusion matches upstream and requires --diffusion_noise_schedule cosine"
        )
    if getattr(args, "diffusion_steps", 0) < 1:
        raise ValueError("--diffusion_steps must be positive")
    if not 0 < getattr(args, "jodo_training_time_eps", 1e-05) < 1:
        raise ValueError("--jodo_training_time_eps must lie in (0, 1)")
    if not 0 < getattr(args, "jodo_sampling_time_eps", 0.001) < 1:
        raise ValueError("--jodo_sampling_time_eps must lie in (0, 1)")
if args.probabilistic_model == "edm_diffusion":
    if args.model != "egnn_dynamics":
        raise ValueError("edm_diffusion requires --model egnn_dynamics")
    if getattr(args, "prior", None) not in {"gaussian", "haar_frame", "o3_frame"}:
        raise ValueError("edm_diffusion requires a Gaussian or frame prior")
    edm_schedule = getattr(args, "diffusion_noise_schedule", "")
    if not (
        edm_schedule in {"learned", "cosine"} or edm_schedule.startswith("polynomial_")
    ):
        raise ValueError("edm_diffusion requires an original EDM noise schedule")
    if getattr(args, "diffusion_steps", 0) < 1:
        raise ValueError("--diffusion_steps must be positive")
    if (
        edm_schedule == "learned"
        and getattr(args, "diffusion_loss_type", None) != "vlb"
    ):
        raise ValueError("the original learned EDM schedule requires the VLB objective")
if getattr(args, "lr_plateau_patience_epochs", 0) < 0:
    raise ValueError("--lr_plateau_patience_epochs must be non-negative")
if not 0 < getattr(args, "lr_plateau_factor", 0.5) < 1:
    raise ValueError("--lr_plateau_factor must lie strictly between 0 and 1")
if getattr(args, "lr_plateau_min_lr", 0.0) < 0:
    raise ValueError("--lr_plateau_min_lr must be non-negative")
if getattr(args, "checkpoint_metric", "auto") == "auto":
    args.checkpoint_metric = (
        "atom_stability" if getattr(args, "skip_eval_loss", False) else "val_loss"
    )
if args.checkpoint_metric == "atom_stability" and (
    not (
        args.probabilistic_model in {"edm_diffusion", "jodo_diffusion"}
        and (
            args.dataset.startswith("qm9")
            or args.dataset in {"geom", "geom_jodo", "cmcds_imb_edm"}
        )
    )
):
    raise ValueError(
        "--checkpoint_metric atom_stability is currently supported only for direct QM9/GEOM diffusion training"
    )
if getattr(args, "skip_eval_loss", False) and args.checkpoint_metric == "val_loss":
    raise ValueError("--skip_eval_loss requires --checkpoint_metric atom_stability")
if (
    getattr(args, "skip_eval_loss", False)
    and getattr(args, "lr_plateau_patience_epochs", 0) > 0
):
    raise ValueError(
        "--skip_eval_loss is incompatible with the validation-loss LR plateau scheduler"
    )
if getattr(args, "max_eval_batches", 0) < 0:
    raise ValueError("--max_eval_batches must be non-negative")
if getattr(args, "stability_batch_size", 100) < 1:
    raise ValueError("--stability_batch_size must be positive")
seed = utils.seed_everything(args)
args.seed = seed
if getattr(args, "loader_seed", None) is None:
    args.loader_seed = seed
if args.is_main_process:
    print(
        f"Reproducibility: seed={seed}, loader_seed={args.loader_seed}, deterministic={bool(getattr(args, 'deterministic', False))}; DDP world_size={args.world_size}, local/global/effective batch={args.batch_size}/{args.global_batch_size}/{args.effective_batch_size}; gradient accumulation={args.gradient_accumulation_steps}"
    )
utils.configure_cuda(args, device)
if args.is_main_process:
    utils.create_folders(args)
if args.ddp:
    dist.barrier()
if args.no_wandb or not args.is_main_process:
    mode = "disabled"
else:
    mode = "online" if args.online else "offline"
kwargs = {
    "entity": args.wandb_usr,
    "name": args.exp_name,
    "project": "e3_diffusion",
    "config": args,
    "settings": wandb.Settings(_disable_stats=False),
    "reinit": True,
    "mode": mode,
}
wandb.init(**kwargs)
wandb.save("*.txt")
if args.ddp or int(getattr(args, "num_train", -1)) >= 0:
    torch.manual_seed(int(args.seed))
dataloaders, charge_scale = dataset.retrieve_dataloaders(args)
if args.ddp:
    training_permutation = getattr(dataloaders["train"].dataset, "perm", None)
    if training_permutation is None:
        subset_payload = f"identity:{len(dataloaders['train'].dataset)}"
    else:
        subset_payload = training_permutation.detach().cpu().numpy().tobytes()
    subset_digest = hashlib.sha256(
        subset_payload
        if isinstance(subset_payload, bytes)
        else subset_payload.encode("utf-8")
    ).hexdigest()
    rank_digests = [None] * args.world_size
    dist.all_gather_object(rank_digests, subset_digest)
    if len(set(rank_digests)) != 1:
        raise RuntimeError(
            f"DDP ranks selected different training subsets: {rank_digests}"
        )
    if args.is_main_process:
        print(f"DDP training-subset SHA256: {subset_digest}")
if args.is_main_process:
    print(
        "Dataset sizes: "
        + ", ".join(
            (f"{split}={len(loader.dataset)}" for split, loader in dataloaders.items())
        )
    )
data_dummy = next(iter(dataloaders["train"]))
if len(args.conditioning) > 0:
    print(f"Conditioning on {args.conditioning}")
    property_norms = compute_mean_mad(dataloaders, args.conditioning, args.dataset)
    context_dummy = prepare_context(args.conditioning, data_dummy, property_norms)
    context_node_nf = context_dummy.size(2)
else:
    context_node_nf = 0
    property_norms = None
args.context_node_nf = context_node_nf
model, nodes_dist, prop_dist = get_model(
    args, device, dataset_info, dataloaders["train"]
)
if prop_dist is not None:
    prop_dist.set_normalizer(property_norms)
model = model.to(device)
optim = get_optim(args, model)
lr_scheduler = None
if getattr(args, "lr_plateau_patience_epochs", 0) > 0:
    plateau_checks = max(
        1, math.ceil(args.lr_plateau_patience_epochs / args.test_epochs)
    )
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim,
        mode="min",
        factor=args.lr_plateau_factor,
        patience=plateau_checks,
        threshold=0.0001,
        threshold_mode="rel",
        min_lr=args.lr_plateau_min_lr,
    )
    if args.is_main_process:
        print(
            f"Validation-loss LR plateau scheduler: patience={args.lr_plateau_patience_epochs} epochs ({plateau_checks} validation checks at cadence {args.test_epochs}), factor={args.lr_plateau_factor:g}, min_lr={args.lr_plateau_min_lr:g}"
        )
gradnorm_queue = utils.Queue()
gradnorm_queue.add(3000)


def check_mask_correct(variables, node_mask):
    for variable in variables:
        if len(variable) > 0:
            assert_correctly_masked(variable, node_mask)


def main():
    if args.resume is not None:
        resume_model_path = utils.resolve_resume_model_path(args.resume)
        optim_path = join(args.resume, "optim.npy")
        print(f"Resuming model from {resume_model_path}")
        print(f"Resuming optimizer from {optim_path}")
        flow_state_dict = torch.load(resume_model_path, map_location=device)
        optim_state_dict = torch.load(optim_path, map_location=device)
        model.load_state_dict(flow_state_dict)
        optim.load_state_dict(optim_state_dict)
        scheduler_path = join(args.resume, "lr_scheduler.npy")
        if lr_scheduler is not None and os.path.isfile(scheduler_path):
            print(f"Resuming LR scheduler from {scheduler_path}")
            lr_scheduler.load_state_dict(
                torch.load(scheduler_path, map_location=device)
            )
    if args.ddp:
        if args.dp and args.is_main_process:
            print("DDP enabled; ignoring the legacy --dp setting.")
        model_dp = DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            broadcast_buffers=False,
        )
        if args.is_main_process:
            print(f"Training using DistributedDataParallel on {args.world_size} GPUs")
    elif args.dp and torch.cuda.device_count() > 1:
        print(f"Training using {torch.cuda.device_count()} GPUs")
        model_dp = torch.nn.DataParallel(model.cpu())
        model_dp = model_dp.cuda()
    else:
        model_dp = model
    if args.ema_decay > 0:
        model_ema = copy.deepcopy(model)
        if args.resume is not None:
            resume_ema_path = join(args.resume, "generative_model_ema.npy")
            if os.path.isfile(resume_ema_path):
                print(f"Resuming EMA model from {resume_ema_path}")
                model_ema.load_state_dict(
                    torch.load(resume_ema_path, map_location=device)
                )
        ema = flow_utils.EMA(args.ema_decay)
        if not args.ddp and args.dp and (torch.cuda.device_count() > 1):
            model_ema_dp = torch.nn.DataParallel(model_ema)
        else:
            model_ema_dp = model_ema
    else:
        ema = None
        model_ema = model
        model_ema_dp = model_dp
    if args.ddp:
        process_seed = int(args.seed) + int(args.rank)
        torch.manual_seed(process_seed)
        torch.cuda.manual_seed(process_seed)
    best_nll_val = 100000000.0
    best_nll_test = 100000000.0
    best_atom_stability = -1.0
    best_atom_stability_epoch = -1
    for epoch in range(args.start_epoch, args.n_epochs):
        train_sampler = getattr(dataloaders["train"], "sampler", None)
        if args.ddp and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        start_epoch = time.time()
        completed_this_epoch = train_epoch(
            args=args,
            loader=dataloaders["train"],
            epoch=epoch,
            model=model,
            model_dp=model_dp,
            model_ema=model_ema,
            ema=ema,
            device=device,
            dtype=dtype,
            property_norms=property_norms,
            nodes_dist=nodes_dist,
            dataset_info=dataset_info,
            gradnorm_queue=gradnorm_queue,
            optim=optim,
            prop_dist=prop_dist,
        )
        args.completed_train_steps = int(
            getattr(args, "completed_train_steps", epoch * len(dataloaders["train"]))
        ) + int(completed_this_epoch)
        if args.is_main_process:
            print(f"Epoch took {time.time() - start_epoch:.1f} seconds.")
            print(
                f"Completed optimizer steps: {args.completed_train_steps}"
                + (f"/{args.max_train_steps}" if args.max_train_steps > 0 else "")
            )
        if args.ddp:
            dist.barrier()
        if (
            args.is_main_process
            and args.save_model
            and (args.ema_decay > 0)
            and (args.ema_save_epochs > 0)
            and (epoch % args.ema_save_epochs == 0)
        ):
            periodic_ema_path = "outputs/%s/generative_model_ema_%d.npy" % (
                args.exp_name,
                epoch,
            )
            utils.save_model(model_ema, periodic_ema_path)
            print(
                f"Saved mandatory periodic EMA checkpoint (cadence={args.ema_save_epochs} epochs): {periodic_ema_path}"
            )
        if (
            args.is_main_process
            and args.save_model
            and (args.checkpoint_save_epochs > 0)
            and (epoch % args.checkpoint_save_epochs == 0)
        ):
            args.current_epoch = epoch + 1
            checkpoint_dir = "outputs/%s/checkpoints/epoch_%06d" % (
                args.exp_name,
                epoch,
            )
            os.makedirs(checkpoint_dir, exist_ok=True)
            utils.save_model(optim, join(checkpoint_dir, "optim.npy"))
            utils.save_model(model, join(checkpoint_dir, "generative_model.npy"))
            if args.ema_decay > 0:
                utils.save_model(
                    model_ema, join(checkpoint_dir, "generative_model_ema.npy")
                )
            if lr_scheduler is not None:
                utils.save_model(lr_scheduler, join(checkpoint_dir, "lr_scheduler.npy"))
            with open(
                join(checkpoint_dir, "args.pickle"), "wb"
            ) as checkpoint_args_file:
                pickle.dump(args, checkpoint_args_file)
            print(
                f"Saved mandatory periodic resumable checkpoint (cadence={args.checkpoint_save_epochs} epochs, epoch={epoch}): {checkpoint_dir}"
            )
        if args.is_main_process and epoch % args.test_epochs == 0:
            if hasattr(model, "log_info"):
                wandb.log(model.log_info(), commit=True)
            run_generation = epoch > 0 and not args.no_validation_generation
            stability_metrics = None
            if run_generation and not args.break_train_epoch:
                stability_metrics = analyze_and_save(
                    args=args,
                    epoch=epoch,
                    model_sample=model_ema,
                    nodes_dist=nodes_dist,
                    dataset_info=dataset_info,
                    device=device,
                    prop_dist=prop_dist,
                    n_samples=args.n_stability_samples,
                    batch_size=args.stability_batch_size,
                )
            if args.skip_eval_loss:
                nll_val = nll_test = None
                print(
                    "Skipping held-out losses; selecting checkpoints by generated stability."
                )
            else:
                nll_val = test(
                    args=args,
                    loader=dataloaders["valid"],
                    epoch=epoch,
                    eval_model=model_ema_dp,
                    partition="Val",
                    device=device,
                    dtype=dtype,
                    nodes_dist=nodes_dist,
                    property_norms=property_norms,
                    dataset_info=dataset_info,
                )
                nll_test = test(
                    args=args,
                    loader=dataloaders["test"],
                    epoch=epoch,
                    eval_model=model_ema_dp,
                    partition="Test",
                    device=device,
                    dtype=dtype,
                    nodes_dist=nodes_dist,
                    property_norms=property_norms,
                    dataset_info=dataset_info,
                )
            if lr_scheduler is not None:
                previous_lrs = [group["lr"] for group in optim.param_groups]
                lr_scheduler.step(nll_val)
                current_lrs = [group["lr"] for group in optim.param_groups]
                if current_lrs != previous_lrs:
                    print(
                        f"Validation loss plateaued; reducing learning rate: {previous_lrs} -> {current_lrs}"
                    )
                wandb.log(
                    {
                        "Learning rate": current_lrs[0],
                        "LR plateau/validation loss": nll_val,
                    },
                    commit=True,
                )
            val_loss_improved = nll_val is not None and nll_val < best_nll_val
            if val_loss_improved:
                best_nll_val = nll_val
                best_nll_test = nll_test
            checkpoint_improved = (
                val_loss_improved if args.checkpoint_metric == "val_loss" else False
            )
            current_atom_stability = None
            if args.checkpoint_metric == "atom_stability":
                if stability_metrics is not None:
                    current_atom_stability = float(stability_metrics["atm_stable"])
                    if not math.isfinite(current_atom_stability):
                        raise FloatingPointError(
                            "generated atom stability is not finite"
                        )
                    checkpoint_improved = current_atom_stability > best_atom_stability
                    if checkpoint_improved:
                        best_atom_stability = current_atom_stability
                        best_atom_stability_epoch = epoch
                print(
                    f"Atom-stability checkpoint: current={current_atom_stability}, best={best_atom_stability:.6f}, best_epoch={best_atom_stability_epoch}"
                )
                wandb.log(
                    {
                        "Checkpoint/atom_stability_current": (
                            current_atom_stability
                            if current_atom_stability is not None
                            else float("nan")
                        ),
                        "Checkpoint/atom_stability_best": best_atom_stability,
                        "Checkpoint/atom_stability_best_epoch": best_atom_stability_epoch,
                    },
                    commit=True,
                )
            if checkpoint_improved:
                if args.save_model:
                    args.current_epoch = epoch + 1
                    args.best_atom_stability = best_atom_stability
                    args.best_atom_stability_epoch = best_atom_stability_epoch
                    utils.save_model(optim, "outputs/%s/optim.npy" % args.exp_name)
                    if lr_scheduler is not None:
                        utils.save_model(
                            lr_scheduler, "outputs/%s/lr_scheduler.npy" % args.exp_name
                        )
                    utils.save_model(
                        model, "outputs/%s/generative_model.npy" % args.exp_name
                    )
                    if args.ema_decay > 0:
                        utils.save_model(
                            model_ema,
                            "outputs/%s/generative_model_ema.npy" % args.exp_name,
                        )
                    with open("outputs/%s/args.pickle" % args.exp_name, "wb") as f:
                        pickle.dump(args, f)
                if args.save_model:
                    utils.save_model(
                        optim, "outputs/%s/optim_%d.npy" % (args.exp_name, epoch)
                    )
                    utils.save_model(
                        model,
                        "outputs/%s/generative_model_%d.npy" % (args.exp_name, epoch),
                    )
                    if args.ema_decay > 0:
                        utils.save_model(
                            model_ema,
                            "outputs/%s/generative_model_ema_%d.npy"
                            % (args.exp_name, epoch),
                        )
                    with open(
                        "outputs/%s/args_%d.pickle" % (args.exp_name, epoch), "wb"
                    ) as f:
                        pickle.dump(args, f)
            if nll_val is not None:
                print("Val loss: %.4f \t Test loss:  %.4f" % (nll_val, nll_test))
                print(
                    "Best val loss: %.4f \t Best test loss:  %.4f"
                    % (best_nll_val, best_nll_test)
                )
                wandb.log({"Val loss ": nll_val}, commit=True)
                wandb.log({"Test loss ": nll_test}, commit=True)
                wandb.log(
                    {"Best cross-validated test loss ": best_nll_test}, commit=True
                )
        if args.ddp:
            dist.barrier()
        if (
            args.max_train_steps > 0
            and args.completed_train_steps >= args.max_train_steps
        ):
            if args.is_main_process:
                print(
                    f"Reached requested optimizer-step budget: {args.max_train_steps}"
                )
            break


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
