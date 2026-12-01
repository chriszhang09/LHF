"""Clip FP32 gradients using a double-precision norm reduction."""
import torch

@torch.no_grad()
def clip_grad_norm_safe(parameters, max_norm=10.):
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0., dtype=torch.float64)
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(g.double()) for g in grads]))
    if not torch.isfinite(norm):
        raise RuntimeError('NaN or Inf gradient; optimizer update refused')
    coefficient = (max_norm / (norm + 1e-6)).clamp(max=1.)
    for gradient in grads:
        gradient.mul_(coefficient.to(gradient))
    return norm
