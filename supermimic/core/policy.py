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


@torch.no_grad()
def warm_start_actor_from_checkpoint(policy, norm, checkpoint, history_length: int = 4, warm_count: int = 500_000):
    """Transfer actor weights & proprioceptive normalizer stats from a flat or matching checkpoint.

    Supports exact input-dim match as well as flat -> rough expansion where each
    history frame appends extra exteroceptive channels (e.g. ``height_scan``) whose
    first-layer input weights are zero-initialized so step-0 behavior matches the
    source policy exactly.
    """
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    src_actor_sd = {
        k[len('actor.'):]: v for k, v in saved['model_state_dict'].items() if k.startswith('actor.')
    }
    dst_actor_sd = policy.actor.state_dict()
    if set(src_actor_sd.keys()) != set(dst_actor_sd.keys()):
        raise ValueError(
            f'Actor architecture mismatch between {checkpoint} ({sorted(src_actor_sd)}) '
            f'and target ({sorted(dst_actor_sd)})'
        )
    src_in = int(src_actor_sd['0.weight'].shape[1])
    dst_in = int(dst_actor_sd['0.weight'].shape[1])
    if src_in % history_length != 0 or dst_in % history_length != 0:
        raise ValueError(f'Expected obs dims divisible by history_length={history_length}: {src_in} -> {dst_in}')
    src_frame = src_in // history_length
    dst_frame = dst_in // history_length
    if src_frame > dst_frame:
        raise ValueError(f'Source frame dim {src_frame} exceeds target frame dim {dst_frame}')

    new_sd = {}
    for k, dst_v in dst_actor_sd.items():
        src_v = src_actor_sd[k].to(device=dst_v.device, dtype=dst_v.dtype)
        if k == '0.weight' and src_in != dst_in:
            w = torch.zeros_like(dst_v)
            for f in range(history_length):
                w[:, f * dst_frame : f * dst_frame + src_frame] = src_v[:, f * src_frame : (f + 1) * src_frame]
            new_sd[k] = w
        else:
            if src_v.shape != dst_v.shape:
                raise ValueError(f'Shape mismatch on actor.{k}: {src_v.shape} vs {dst_v.shape}')
            new_sd[k] = src_v
    policy.actor.load_state_dict(new_sd, strict=True)

    src_norm = saved['obs_norm_state_dict']
    dst_mean = norm._mean.clone()
    dst_var = norm._var.clone()
    dst_std = norm._std.clone()
    if src_in != dst_in:
        # Sensible neutral defaults for appended height_scan channels until warmup stats populate them.
        dst_mean.fill_(0.2)
        dst_var.fill_(0.04)
        dst_std.fill_(0.2)
    s_mean = src_norm['_mean'].to(device=dst_mean.device, dtype=dst_mean.dtype)
    s_var = src_norm['_var'].to(device=dst_var.device, dtype=dst_var.dtype)
    s_std = src_norm['_std'].to(device=dst_std.device, dtype=dst_std.dtype)
    for f in range(history_length):
        dst_mean[:, f * dst_frame : f * dst_frame + src_frame] = s_mean[:, f * src_frame : (f + 1) * src_frame]
        dst_var[:, f * dst_frame : f * dst_frame + src_frame] = s_var[:, f * src_frame : (f + 1) * src_frame]
        dst_std[:, f * dst_frame : f * dst_frame + src_frame] = s_std[:, f * src_frame : (f + 1) * src_frame]
    norm._mean.copy_(dst_mean)
    norm._var.copy_(dst_var)
    norm._std.copy_(dst_std)
    norm.count.fill_(min(int(src_norm.get('count', warm_count)), int(warm_count)))
    return src_frame, dst_frame
