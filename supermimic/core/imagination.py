"""Short-horizon analytic policy gradients and detached GAE critic targets."""
from contextlib import contextmanager
import torch
from torch import nn
from .normalization import RunningNorm


@contextmanager
def freeze_parameters(*modules):
    original = [(p, p.requires_grad) for m in modules for p in m.parameters()]
    try:
        for p, _ in original: p.requires_grad_(False)
        yield
    finally:
        for p, value in original: p.requires_grad_(value)


class ValueModel(nn.Module):
    def __init__(self, input_dim, normalize=False, layer_norm=False):
        super().__init__()
        self.norm=RunningNorm(input_dim) if normalize else nn.Identity()
        self.layer_norm=bool(layer_norm)
        if self.layer_norm:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
                nn.Linear(128, 1),
            )
        else:
            self.net = nn.Sequential(nn.Linear(input_dim, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        x = self.norm(x)
        dtype = getattr(self, 'mlp_dtype', None)
        if dtype is None:
            return self.net(x).squeeze(-1)
        with torch.autocast('cuda', dtype=dtype):
            return self.net(x).float().squeeze(-1)


def critic_input(wm, state, previous, context, command):
    base = wm.inputs(state, previous, context)
    if getattr(wm,'statistics_mode','fixed') != 'running':
        base = (base-wm.input_mean)/wm.input_std
    return torch.cat((base, command), -1)


@torch.no_grad()
def gae_targets(rewards, continuations, values, gamma=0.99, lam=0.95):
    if values.shape[0] != rewards.shape[0] + 1:
        raise ValueError('Need H+1 value predictions for H transitions')
    result = values[-1]
    targets = []
    for t in reversed(range(rewards.shape[0])):
        result = rewards[t] + gamma * continuations[t] * ((1-lam) * values[t+1] + lam * result)
        targets.append(result)
    return torch.stack(targets[::-1])


def compute_v_max(env, gamma, amp=None, critic_value_clamp=-1.0):
    """Upper bound on value/GAE targets matching official ActorCriticPolicyLearner.

    - ``critic_value_clamp == 0``: disabled (returns None).
    - ``critic_value_clamp > 0``: explicit upper bound.
    - ``critic_value_clamp < 0``: analytic ``max_step_reward / (1 - gamma)`` derived
      from the active positive reward term weights (and AMP lerp/coef if enabled).
    """
    if critic_value_clamp == 0.0:
        return None
    if critic_value_clamp > 0.0:
        return float(critic_value_clamp)
    manager = env.reward_manager
    dt = env.step_dt if getattr(env.cfg, 'scale_rewards_by_dt', True) else 1.0
    max_task = dt * sum(
        float(manager.get_term_cfg(name).weight)
        for name in manager.active_terms
        if manager.get_term_cfg(name).weight > 0.0
    )
    if amp is not None:
        d = amp.discriminator
        lerp = float(d.task_reward_lerp)
        style_max = float(d.amp_reward_coef)
        max_step = (1.0 - lerp) * style_max + lerp * max_task if lerp > 0.0 else style_max
    else:
        max_step = max_task
    return max_step / max(1.0 - float(gamma), 1e-6)


def update_critic(critic, optimizer, rollout, epochs=2, minibatches=4, return_tensor=False, gamma=0.99, lam=0.95, return_metrics=False, v_max=None, compile_step=False, compile_mode='default', update_norm=True):
    x = rollout['critic_inputs'].detach()
    if update_norm and isinstance(getattr(critic,'norm',None),RunningNorm):
        critic.norm.update(x)
    with torch.no_grad():
        values = critic(x)
        targets = gae_targets(rollout['rewards'].detach(), rollout['continuations'].detach(), values, gamma=gamma, lam=lam)
        if v_max is not None:
            targets = targets.clamp(min=-v_max, max=v_max)
        if return_metrics:
            residual = (values[:-1] - targets).square()
            alive = torch.cat((torch.ones_like(rollout['continuations'][:1]),
                               rollout['continuations'].detach().cumprod(0)[:-1]), 0)
            diagnostics = {
                'critic_target_abs_max': targets.abs().amax(),
                'critic_value_abs_max': values.abs().amax(),
                'critic_target_std': targets.std(unbiased=False),
                'critic_input_abs_max': x.abs().amax(),
                'imagined_reward_abs_max': rollout['rewards'].detach().abs().amax(),
                'critic_mse_before': residual.mean(),
                'critic_alive_weighted_mse': (residual * alive).sum() / alive.sum().clamp_min(1),
            }
    x, targets = x[:-1].flatten(0, 1), targets.flatten()
    if compile_step:
        loss_fn = getattr(critic, '_compiled_mse', None)
        if loss_fn is None:
            def _mse_loss(xb, tb):
                return (critic(xb) - tb).square().mean()
            loss_fn = torch.compile(_mse_loss, mode=compile_mode)
            critic._compiled_mse = loss_fn
    else:
        loss_fn = lambda xb, tb: (critic(xb) - tb).square().mean()

    usable = (len(x) // minibatches) * minibatches
    losses = []
    for _ in range(epochs):
        if usable >= minibatches:
            batches = torch.randperm(usable, device=x.device).view(minibatches, -1)
        else:
            batches = torch.randperm(len(x), device=x.device).tensor_split(minibatches)
        for indices in batches:
            if not len(indices): continue
            loss = loss_fn(x[indices], targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
    result = torch.stack(losses).mean()
    if return_metrics:
        return result, diagnostics
    return result if return_tensor else float(result)


def survival_weights(continuations, graph_safe=False):
    """PartyMimic objective.py (MIT). Avoid cumprod backward's host zero check."""
    if not graph_safe or not continuations.requires_grad:
        return continuations.cumprod(0)
    product = torch.ones_like(continuations[0])
    prefix = []
    for step in continuations.unbind(0):
        product = product * step
        prefix.append(product)
    return torch.stack(prefix)


def actor_extras(objective, discounts, weights, cost, screen, cont, modes, timeouts):
    """Keep the clearance gradient local to the actor, independent of survival incentives."""
    extra = {}
    if cost is not None:
        penalty = (discounts * weights.detach() * cost).sum(0)
        objective = objective - penalty
        extra['clearance_cost'] = penalty.detach().mean()
    if screen:
        from .scenario import imagined_risk
        extra['scene_risk'] = imagined_risk(cont, modes, timeouts)
    return objective, extra
