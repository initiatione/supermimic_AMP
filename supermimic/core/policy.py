"""WMRL policy initialization and checkpoint loading."""
from pathlib import Path
import torch
from torch import nn
from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.modules.normalizer import EmpiricalNormalization

ROOT = Path(__file__).resolve().parents[2]


class _CudaGraphEmpiricalNormalization(EmpiricalNormalization):
    """EmpiricalNormalization with in-place _std update for CUDA graph pointer stability."""

    @torch.jit.unused
    @torch.no_grad()
    def update_device(self, x):
        """EmpiricalNormalization with a device-side sample cap for collection."""
        next_count = self.count + x.shape[0]
        active = self.count < self.until if self.until is not None else next_count > 0
        rate = x.shape[0] / next_count.clamp_min(1)
        mean = x.mean(dim=0, keepdim=True)
        delta = mean - self._mean
        new_mean = self._mean + rate * delta
        var = x.var(dim=0, unbiased=False, keepdim=True)
        new_var = self._var + rate * (var - self._var + delta * (mean - new_mean))
        self._mean.copy_(torch.where(active, new_mean, self._mean))
        self._var.copy_(torch.where(active, new_var, self._var))
        self._std.copy_(torch.where(active, new_var.sqrt(), self._std))
        self.count.copy_(torch.where(active, next_count, self.count))

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        std_buf = self._std
        super().update(x)
        if self._std is not std_buf:
            std_buf.copy_(self._std)
            self._std = std_buf


def build_ln_gelu_mlp(input_dim: int, hidden_dims: tuple[int, ...] | list[int], output_dim: int) -> nn.Sequential:
    """Official SuperMimic MLP: ``input_dim -> (Linear -> LayerNorm -> GELU)* -> Linear(output_dim)``."""
    layers: list[nn.Module] = []
    curr = int(input_dim)
    for h in hidden_dims:
        h = int(h)
        layers.extend((nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()))
        curr = h
    layers.append(nn.Linear(curr, int(output_dim)))
    return nn.Sequential(*layers)


def _infer_sequential_arch(weights: dict, prefix: str) -> tuple[int, tuple[int, ...], int, bool]:
    indexed = []
    has_layer_norm = False
    tag = f'{prefix}.'
    for k, v in weights.items():
        if k.startswith(tag) and k.endswith('.weight'):
            mid = k[len(tag):-len('.weight')]
            if mid.isdigit():
                if v.ndim == 2:
                    indexed.append((int(mid), v))
                elif v.ndim == 1:
                    has_layer_norm = True
    indexed.sort(key=lambda pair: pair[0])
    if len(indexed) < 2:
        raise ValueError(f'Could not infer MLP architecture for {prefix!r}')
    in_dim = int(indexed[0][1].shape[1])
    hidden_dims = tuple(int(w.shape[0]) for _, w in indexed[:-1])
    out_dim = int(indexed[-1][1].shape[0])
    return in_dim, hidden_dims, out_dim, has_layer_norm


def create_policy(
    device,
    actor_obs=384,
    critic_obs=864,
    actions=29,
    actor_layer_norm=False,
    actor_hidden_dims=(512, 256, 128),
    critic_hidden_dims=(512, 256, 128),
):
    """Random policy with a small action head; preserves exported ONNX/checkpoint schema."""
    actor_hidden = [int(h) for h in actor_hidden_dims]
    critic_hidden = [int(h) for h in critic_hidden_dims]
    policy = ActorCritic(
        actor_obs,
        critic_obs,
        actions,
        actor_hidden_dims=actor_hidden,
        critic_hidden_dims=critic_hidden,
        activation='elu',
    ).to(device)
    if actor_layer_norm:
        policy.actor = build_ln_gelu_mlp(actor_obs, actor_hidden, actions).to(device)
        print(f'Actor MLP (LayerNorm+GELU): {policy.actor}')
    torch.nn.init.orthogonal_(policy.actor[-1].weight, gain=0.01)
    torch.nn.init.zeros_(policy.actor[-1].bias)
    norm = _CudaGraphEmpiricalNormalization([actor_obs], until=1e8).to(device)
    policy.eval(); norm.eval()
    return policy, norm


def load_policy(checkpoint, device):
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    weights = saved['model_state_dict']
    actor_obs, actor_hidden, actions, actor_ln = _infer_sequential_arch(weights, 'actor')
    critic_obs, critic_hidden, _, _ = _infer_sequential_arch(weights, 'critic')
    policy, norm = create_policy(
        device,
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        actor_layer_norm=actor_ln,
        actor_hidden_dims=actor_hidden,
        critic_hidden_dims=critic_hidden,
    )
    policy.load_state_dict(saved['model_state_dict'], strict=True)
    norm.load_state_dict(saved['obs_norm_state_dict'], strict=True)
    return policy, norm
