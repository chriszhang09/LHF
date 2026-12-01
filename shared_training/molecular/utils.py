import numpy as np
import getpass
import os
import random
from pathlib import Path
import torch
from contextlib import nullcontext


def seed_everything(args):
    """Seed every RNG used by training and configure deterministic kernels.

    Run this before DataLoaders and models are
    constructed so that both batch order and parameter initialization are
    reproducible.
    """
    seed = int(getattr(args, 'seed', 42))
    deterministic = bool(getattr(args, 'deterministic', False))
    if deterministic:
        # Required by deterministic CUDA matrix multiplications.  ``setdefault``
        # preserves an explicit cluster/user choice.
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(
            True,
            warn_only=bool(getattr(args, 'deterministic_warn_only', True)),
        )

    return seed


def configure_cuda(args, device):
    """Configure numerics for a single modern NVIDIA training GPU."""
    if device.type == 'mps':
        print(
            'Apple MPS device enabled; FP32 training; '
            f'fallback={os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0")}; '
            f'prefer_metal={os.environ.get("PYTORCH_MPS_PREFER_METAL", "0")}')
        return
    if device.type != 'cuda':
        print('CUDA disabled; running on CPU.')
        return

    deterministic = bool(getattr(args, 'deterministic', False))
    use_tf32 = bool(getattr(args, 'tf32', False)) and not deterministic
    torch.backends.cuda.matmul.allow_tf32 = use_tf32
    torch.backends.cudnn.allow_tf32 = use_tf32
    if use_tf32:
        torch.set_float32_matmul_precision('high')
    elif deterministic:
        torch.set_float32_matmul_precision('highest')

    use_amp = bool(getattr(args, 'amp', False)) and not deterministic
    if use_amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            '--amp requests BF16, but this CUDA device does not support it')

    properties = torch.cuda.get_device_properties(device)
    memory_gib = properties.total_memory / 1024 ** 3
    print(
        f'CUDA device: {properties.name} ({memory_gib:.1f} GiB); '
        f'BF16 autocast={use_amp}; TF32={use_tf32}; '
        f'deterministic={deterministic}')
    if deterministic and (getattr(args, 'amp', False) or
                          getattr(args, 'tf32', False)):
        print('Deterministic mode overrides --amp/--tf32 and uses full FP32.')


def cuda_autocast(args, device):
    """Return BF16 autocast on CUDA, otherwise a no-op context."""
    if (device.type == 'cuda' and getattr(args, 'amp', False) and
            not getattr(args, 'deterministic', False)):
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()

# Folders
def create_folders(args):
    try:
        os.makedirs('outputs')
    except OSError:
        pass

    try:
        os.makedirs('outputs/' + args.exp_name)
    except OSError:
        pass


# Model checkpoints
def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(model, path):
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def resolve_resume_model_path(resume_dir):
    """Return the raw model checkpoint used to resume optimizer training.

    Current training jobs save ``generative_model.npy``.  Older launchers
    referred to the same checkpoint as ``flow.npy``, so retain that filename
    as a fallback for existing experiments.  The EMA checkpoint is
    deliberately excluded: its parameters do not correspond to the saved
    optimizer state.
    """
    resume_dir = Path(resume_dir)
    candidates = (
        resume_dir / 'generative_model.npy',
        resume_dir / 'flow.npy',
    )
    for checkpoint in candidates:
        if checkpoint.is_file():
            return checkpoint
    checked = ', '.join(str(path) for path in candidates)
    raise FileNotFoundError(
        f'no resumable model checkpoint found; checked: {checked}')


#Gradient clipping
class Queue():
    def __init__(self, max_len=50):
        self.items = []
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def add(self, item):
        self.items.insert(0, item)
        if len(self) > self.max_len:
            self.items.pop()

    def mean(self):
        return np.mean(self.items)

    def std(self):
        return np.std(self.items)


def gradient_clipping(
        flow, gradnorm_queue, max_grad=None, disable_log=False):
    # Allow gradient norm to be 150% + 2 * stdev of the recent history.
    max_grad_norm = 1.5 * gradnorm_queue.mean() + 2 * gradnorm_queue.std()
    if max_grad is not None:
        if max_grad <= 0:
            raise ValueError('adaptive gradient cap must be positive')
        max_grad_norm = min(max_grad_norm, float(max_grad))

    # Clips gradient and returns the norm
    grad_norm = torch.nn.utils.clip_grad_norm_(
        flow.parameters(), max_norm=max_grad_norm, norm_type=2.0)

    if float(grad_norm) > max_grad_norm:
        gradnorm_queue.add(float(max_grad_norm))
    else:
        gradnorm_queue.add(float(grad_norm))

    if float(grad_norm) > max_grad_norm and not disable_log:
        print(f'Clipped gradient with value {grad_norm:.1f} '
              f'while allowed {max_grad_norm:.1f}')
    return grad_norm


# Rotation data augmntation
def random_rotation(x):
    bs, n_nodes, n_dims = x.size()
    device = x.device
    angle_range = np.pi * 2
    if n_dims == 2:
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        R_row0 = torch.cat([cos_theta, -sin_theta], dim=2)
        R_row1 = torch.cat([sin_theta, cos_theta], dim=2)
        R = torch.cat([R_row0, R_row1], dim=1)

        x = x.transpose(1, 2)
        x = torch.matmul(R, x)
        x = x.transpose(1, 2)

    elif n_dims == 3:

        # Build Rx
        Rx = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Rx[:, 1:2, 1:2] = cos
        Rx[:, 1:2, 2:3] = sin
        Rx[:, 2:3, 1:2] = - sin
        Rx[:, 2:3, 2:3] = cos

        # Build Ry
        Ry = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Ry[:, 0:1, 0:1] = cos
        Ry[:, 0:1, 2:3] = -sin
        Ry[:, 2:3, 0:1] = sin
        Ry[:, 2:3, 2:3] = cos

        # Build Rz
        Rz = torch.eye(3).unsqueeze(0).repeat(bs, 1, 1).to(device)
        theta = torch.rand(bs, 1, 1).to(device) * angle_range - np.pi
        cos = torch.cos(theta)
        sin = torch.sin(theta)
        Rz[:, 0:1, 0:1] = cos
        Rz[:, 0:1, 1:2] = sin
        Rz[:, 1:2, 0:1] = -sin
        Rz[:, 1:2, 1:2] = cos

        x = x.transpose(1, 2)
        x = torch.matmul(Rx, x)
        #x = torch.matmul(Rx.transpose(1, 2), x)
        x = torch.matmul(Ry, x)
        #x = torch.matmul(Ry.transpose(1, 2), x)
        x = torch.matmul(Rz, x)
        #x = torch.matmul(Rz.transpose(1, 2), x)
        x = x.transpose(1, 2)
    else:
        raise Exception("Not implemented Error")

    return x.contiguous()


# Other utilities
