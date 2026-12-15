"""Optimizer factories supporting official SuperMimic Muon+Adam hybrid and legacy Adam."""
from __future__ import annotations

from collections.abc import Iterable
import torch
from torch import nn


class CompositeOptimizer:
    """Drop-in optimizer wrapper coordinating Adam and Muon parameter groups."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        if not optimizers:
            raise ValueError('CompositeOptimizer requires at least one optimizer')
        self.optimizers = list(optimizers)

    @property
    def param_groups(self) -> list[dict]:
        return [group for opt in self.optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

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
    muon = torch.optim.Muon(hidden, lr=lr, adjust_lr_fn='match_rms_adamw')
    return CompositeOptimizer([adam, muon])
