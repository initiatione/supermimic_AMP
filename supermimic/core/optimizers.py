"""Optimizer factories supporting official SuperMimic Muon+Adam hybrid and legacy Adam."""
from __future__ import annotations

from collections.abc import Iterable
import torch
from torch import nn


@torch.no_grad()
def _device_muon_step(optimizer):
    """Adapted from PartyMimic optim.py (see licenses/PartyMimic.MIT).

    Keep the native state layout and weight decay, but never extract LR to Python.
    """
    from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

    for group in optimizer.param_groups:
        lr, momentum = group['lr'], group['momentum']
        for p in group['params']:
            if p.grad is None:
                continue
            state = optimizer.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p.grad)
            buf = state['momentum_buffer']
            buf.lerp_(p.grad, 1 - momentum)
            direction = p.grad.lerp(buf, momentum) if group['nesterov'] else buf
            direction = _zeropower_via_newtonschulz(
                direction, group['ns_coefficients'], group['ns_steps'], group['eps'])
            scale = _adjust_lr(1.0, group['adjust_lr_fn'], p.shape)
            p.mul_(1 - lr * group['weight_decay'])
            p.add_(direction.to(p.dtype) * (-scale * lr))


def _batched_orthogonalize(directions, group):
    """Run Muon's Newton-Schulz iteration independently for equal-shaped matrices."""
    a, b, c = group['ns_coefficients']
    # Cast directly into the batch. Avoid allocating a second FP32 stack.
    x = directions[0].new_empty((len(directions), *directions[0].shape), dtype=torch.bfloat16)
    torch._foreach_copy_(list(x.unbind()), list(directions))
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp_min_(group['eps']))
    for _ in range(group['ns_steps']):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return x.mT if transpose else x


@torch.no_grad()
def _batched_muon_step(optimizer):
    """Group only active, compatible weights. Preserve native per-parameter momentum."""
    from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

    for group in optimizer.param_groups:
        buckets = {}
        for p in group['params']:
            if p.grad is not None:
                buckets.setdefault((p.device, p.dtype, p.shape), []).append(p)
        for params in buckets.values():
            grads = [p.grad for p in params]
            buffers = []
            for p in params:
                state = optimizer.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p.grad)
                buffers.append(state['momentum_buffer'])
            momentum = group['momentum']
            torch._foreach_lerp_(buffers, grads, 1 - momentum)
            directions = torch._foreach_lerp(grads, buffers, momentum) if group['nesterov'] else buffers
            if len(params) == 1:
                updates = [_zeropower_via_newtonschulz(
                    directions[0], group['ns_coefficients'], group['ns_steps'], group['eps'])]
            else:
                updates = _batched_orthogonalize(directions, group).unbind()
            lr = group['lr']
            alpha = -_adjust_lr(1., group['adjust_lr_fn'], params[0].shape) * lr
            torch._foreach_mul_(params, 1 - lr * group['weight_decay'])
            for p, update in zip(params, updates, strict=True):
                if torch.is_tensor(alpha):
                    # Mixed-dtype addcmul avoids materializing scaled FP32 matrices.
                    p.addcmul_(update, alpha)
                else:
                    p.add_(update, alpha=alpha)


def restore_optimizer(optimizer, saved):
    """Restore moments while retaining the runtime capture mode across resumes."""
    modes = [(torch.is_tensor(g['lr']), g.get('capturable')) for g in optimizer.param_groups]
    optimizer.load_state_dict(saved)
    for group, (tensor_lr, capturable) in zip(optimizer.param_groups, modes, strict=True):
        device = group['params'][0].device
        group['lr'] = (torch.as_tensor(group['lr'], device=device, dtype=torch.float32)
                       if tensor_lr else float(group['lr']))
        if capturable is not None:
            group['capturable'] = capturable


class CompositeOptimizer:
    """Drop-in optimizer wrapper coordinating Adam and Muon parameter groups."""

    def __init__(self, optimizers: list[torch.optim.Optimizer], *, batch_muon=False):
        if not optimizers:
            raise ValueError('CompositeOptimizer requires at least one optimizer')
        self.optimizers = list(optimizers)
        self.batch_muon = batch_muon

    @property
    def param_groups(self) -> list[dict]:
        return [group for opt in self.optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step_child(self, opt):
        if isinstance(opt, getattr(torch.optim, 'Muon', ())):
            if self.batch_muon:
                return _batched_muon_step(opt)
            if torch.is_tensor(opt.param_groups[0]['lr']):
                return _device_muon_step(opt)
        return opt.step()

    def step(self) -> None:
        for opt in self.optimizers:
            self.step_child(opt)

    def state_dict(self) -> dict:
        return {
            'composite': True,
            'optimizers': [opt.state_dict() for opt in self.optimizers],
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if state_dict.get('composite'):
            saved = state_dict['optimizers']
            if len(saved) != len(self.optimizers):
                raise ValueError(
                    f'CompositeOptimizer state mismatch: expected {len(self.optimizers)} '
                    f'child optimizers, got {len(saved)}'
                )
            for opt, sd in zip(self.optimizers, saved, strict=True):
                opt.load_state_dict(sd)
            return
        if len(self.optimizers) == 1:
            self.optimizers[0].load_state_dict(state_dict)
            return
        raise ValueError('Cannot load single-optimizer state_dict into multi-optimizer CompositeOptimizer')


def _select_muon_hidden_weights(module: nn.Module, style: str = 'sequential_inner') -> list[nn.Parameter]:
    """Select 2D hidden Linear weights for Muon, matching HybridRobotics/supermimic.

    - ``sequential_inner``: hidden Linear weights between first and last Linear inside each
      ``nn.Sequential`` (e.g. actor MLP, critic MLP).
    - ``trunk_hidden``: all Linear weights after the input projection inside ``module.trunk``
      (for ``WorldModel`` / ``TaskWorldModel``, where output heads live outside ``trunk``).
    """
    hidden: list[nn.Parameter] = []
    seen: set[int] = set()
    if style == 'trunk_hidden' and hasattr(module, 'trunk') and isinstance(module.trunk, nn.Sequential):
        linears = [m for m in module.trunk if isinstance(m, nn.Linear)]
        candidates = linears[1:]
    else:
        candidates = [
            linear
            for seq in module.modules()
            if isinstance(seq, nn.Sequential)
            for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
        ]
    for linear in candidates:
        weight = linear.weight
        if weight.requires_grad and weight.ndim == 2 and id(weight) not in seen:
            hidden.append(weight)
            seen.add(id(weight))
    return hidden


def set_lr(optimizer: torch.optim.Optimizer | CompositeOptimizer, lr: float) -> None:
    """Update learning rate, preserving device-tensor pointers for CUDA graph capture."""
    for group in optimizer.param_groups:
        current = group["lr"]
        if torch.is_tensor(current):
            current.fill_(lr)
        else:
            group["lr"] = lr


def build_optimizer(
    module: nn.Module,
    lr: float,
    optimizer_type: str = 'muon',
    betas: tuple[float, float] = (0.9, 0.999),
    hidden_style: str = 'sequential_inner',
    capturable: bool = False,
    batch_muon: bool = False,
) -> torch.optim.Optimizer | CompositeOptimizer:
    """Build either legacy Adam or official-style Muon (hidden 2D Linear weights) + Adam (rest)."""
    params = list(module.parameters())
    is_cuda = bool(params) and all(p.is_cuda for p in params)
    adam_kwargs: dict = {'betas': betas}
    if is_cuda:
        adam_kwargs['fused'] = True
        if capturable:
            adam_kwargs['capturable'] = True
    adam_lr: float | torch.Tensor = (
        torch.tensor(lr, device=params[0].device, dtype=torch.float32)
        if (is_cuda and capturable)
        else lr
    )

    if optimizer_type == 'adam':
        return torch.optim.Adam(params, lr=adam_lr, **adam_kwargs)
    if optimizer_type != 'muon':
        raise ValueError(f"Unsupported optimizer_type: {optimizer_type!r} (expected 'muon' or 'adam')")
    if not hasattr(torch.optim, 'Muon'):
        raise RuntimeError('torch.optim.Muon is not available in this PyTorch build; use --optimizer adam')

    hidden = _select_muon_hidden_weights(module, style=hidden_style)
    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in params if id(p) not in hidden_ids]
    adam = torch.optim.Adam(rest, lr=adam_lr, **adam_kwargs)
    if not hidden:
        return CompositeOptimizer([adam])
    muon = torch.optim.Muon(hidden, lr=adam_lr.clone() if torch.is_tensor(adam_lr) else lr, adjust_lr_fn='match_rms_adamw')
    return CompositeOptimizer([adam, muon], batch_muon=batch_muon)
