"""Differentiable dynamics with supervised contact logits.

Supports both:
- ``gencoord`` (official HybridRobotics/supermimic): predicts acceleration-level velocity
  deltas [dv_b, dw_b, dvj] in the current root frame, applies semi-implicit substep-weighted
  kinematic integration (no yaw_mat singularity), and scores world-frame pose + joint state
  with Bryson's Rule.
- ``local_increment`` (legacy supermimic_vibed): independent local state increments with
  empirical delta-std scaling, preserved for resuming existing checkpoints.
"""
import torch
from torch import nn
from .state import (
    features,
    delta,
    integrate,
    gencoord_features,
    gencoord_delta,
    gencoord_integrate,
    bryson_state_loss,
    bryson_state_loss_and_groups,
    physical_group_mse,
)
from .normalization import RunningNorm


DYNAMICS_KEYS = ['state', 'next_state', 'action', 'context',
                 'labels/feet_in_contact', 'labels/self_collision_raw']


def _activation_module(name):
    if name == 'gelu':
        return nn.GELU()
    if name == 'silu':
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name!r}")


class WorldModel(nn.Module):
    def __init__(
        self,
        joints,
        context_dim,
        hidden=(2048, 2048, 2048),
        contact_dim=3,
        statistics_mode="fixed",
        dynamics_mode="local_increment",
        wm_loss_mode="delta_std",
        dt=0.02,
        substep_coeff=0.625,
        activation=None,
        nominal_root_pos=0.01,
        nominal_root_ori=0.02,
        nominal_joint_pos=0.1,
        nominal_joint_vel=3.14,
        scale_actions=False,
        action_scale=None,
        action_offset=None,
    ):
        super().__init__()
        if dynamics_mode not in ("local_increment", "gencoord"):
            raise ValueError(f"Unknown dynamics_mode: {dynamics_mode!r}")
        if wm_loss_mode not in ("delta_std", "bryson"):
            raise ValueError(f"Unknown wm_loss_mode: {wm_loss_mode!r}")
        self.joints, self.context_dim, self.contact_dim = joints, context_dim, contact_dim
        self.hidden = tuple(hidden)
        self.statistics_mode = statistics_mode
        self.dynamics_mode = dynamics_mode
        self.wm_loss_mode = wm_loss_mode
        self.dt = float(dt)
        self.substep_coeff = float(substep_coeff)
        self.activation = activation or ("gelu" if dynamics_mode == "gencoord" else "silu")
        self.nominal_root_pos = float(nominal_root_pos)
        self.nominal_root_ori = float(nominal_root_ori)
        self.nominal_joint_pos = float(nominal_joint_pos)
        self.nominal_joint_vel = float(nominal_joint_vel)
        self.scale_actions = bool(scale_actions)

        self.state_dim = 13 + 2 * joints
        self.feature_dim = (10 + 2 * joints) if dynamics_mode == "gencoord" else (13 + 2 * joints)
        self.increment_dim = (6 + joints) if dynamics_mode == "gencoord" else (12 + 2 * joints)
        inp = self.feature_dim + joints + context_dim
        layers = []
        width = inp
        for h in hidden:
            layers.extend((nn.Linear(width, h), nn.LayerNorm(h), _activation_module(self.activation)))
            width = h
        self.trunk = nn.Sequential(*layers)
        self.dynamics = nn.Linear(width, self.increment_dim)
        self.contact = nn.Linear(width, contact_dim)
        nn.init.zeros_(self.dynamics.weight); nn.init.zeros_(self.dynamics.bias)
        self.register_buffer('input_mean', torch.zeros(inp))
        self.register_buffer('input_std', torch.ones(inp))
        self.register_buffer('delta_mean', torch.zeros(self.increment_dim))
        self.register_buffer('delta_std', torch.ones(self.increment_dim))
        self.register_buffer('stats_fitted', torch.tensor(False))
        if self.scale_actions:
            s_buf = torch.ones(joints) if action_scale is None else torch.as_tensor(action_scale, dtype=torch.float32).reshape(joints).clone()
            o_buf = torch.zeros(joints) if action_offset is None else torch.as_tensor(action_offset, dtype=torch.float32).reshape(joints).clone()
            self.register_buffer('action_scale', s_buf)
            self.register_buffer('action_offset', o_buf)
        if statistics_mode == 'running':
            self.input_norm = RunningNorm(inp)
            self.output_norm = RunningNorm(self.increment_dim, eps=1e-4)

    def proc_action(self, action):
        if self.scale_actions:
            return action * self.action_scale + self.action_offset
        return action

    def state_features(self, state):
        return gencoord_features(state) if self.dynamics_mode == "gencoord" else features(state)

    def target_delta(self, state, next_state):
        return gencoord_delta(state, next_state) if self.dynamics_mode == "gencoord" else delta(state, next_state)

    def inputs(self, state, action, context):
        return torch.cat((self.state_features(state), self.proc_action(action), context), -1)

    def apply_dynamics(self, state, increments):
        increments = increments.to(state.dtype)
        if self.dynamics_mode == "gencoord":
            return gencoord_integrate(state, increments, self.dt, self.substep_coeff)
        return integrate(state, increments * self.delta_std + self.delta_mean)

    def state_loss(self, target_state, pred_state):
        if self.wm_loss_mode == "bryson":
            return bryson_state_loss(
                target_state,
                pred_state,
                self.nominal_root_pos,
                self.nominal_root_ori,
                self.nominal_joint_pos,
                self.nominal_joint_vel,
            )
        error = self.target_delta(target_state, pred_state) / self.error_scale()
        return error.square().mean(-1)

    def state_loss_and_groups(self, target_state, pred_state, mask=None):
        """Return ``(per_sample_loss, unweighted_group_mse_4)`` in one pass."""
        if self.wm_loss_mode == "bryson":
            return bryson_state_loss_and_groups(
                target_state,
                pred_state,
                self.nominal_root_pos,
                self.nominal_root_ori,
                self.nominal_joint_pos,
                self.nominal_joint_vel,
                mask=mask,
            )
        error = self.target_delta(target_state, pred_state) / self.error_scale()
        return error.square().mean(-1), physical_group_mse(target_state, pred_state, mask=mask)

    def _delta_floor(self, ref):
        if self.dynamics_mode == "gencoord":
            return ref.new_tensor([0.02] * 3 + [0.05] * 3 + [0.05] * self.joints)
        return ref.new_tensor(
            [0.003] * 3 + [0.005] * 3 + [0.02] * 3 + [0.05] * 3 +
            [0.003] * self.joints + [0.05] * self.joints
        )

    @torch.no_grad()
    def fit_stats(self, state, next_state, action, context):
        if self.statistics_mode == 'running':
            self.update_stats(state, next_state, action, context)
            return
        x = self.inputs(state, action, context).reshape(-1, self.input_mean.numel())
        self.input_mean.copy_(x.mean(0))
        self.input_std.copy_(x.std(0, unbiased=False).clamp_min(0.01))
        if not (self.dynamics_mode == 'gencoord' and self.wm_loss_mode == 'bryson'):
            y = self.target_delta(state, next_state).reshape(-1, self.increment_dim)
            floor = self._delta_floor(y)
            self.delta_mean.copy_(y.mean(0))
            self.delta_std.copy_(torch.maximum(y.std(0, unbiased=False), floor))
        self.stats_fitted.fill_(True)

    @torch.no_grad()
    def update_stats(self, state, next_state, action, context):
        if self.statistics_mode != 'running': return
        self.input_norm.update(self.inputs(state, action, context))
        self.input_mean.copy_(self.input_norm.mean); self.input_std.copy_(self.input_norm.std())
        if not (self.dynamics_mode == 'gencoord' and self.wm_loss_mode == 'bryson'):
            self.output_norm.update(self.target_delta(state, next_state))
            self.delta_mean.copy_(self.output_norm.mean); self.delta_std.copy_(self.output_norm.std())
        self.stats_fitted.fill_(True)

    def error_scale(self):
        return torch.maximum(self.delta_std, self._delta_floor(self.delta_std))

    def forward(self, state, action, context):
        x = (self.inputs(state, action, context) - self.input_mean) / self.input_std
        dtype = getattr(self, 'mlp_dtype', None)
        if dtype is None:
            hidden = self.trunk(x)
            increments, contacts = self.dynamics(hidden), self.contact(hidden)
        else:
            with torch.autocast('cuda', dtype=dtype):
                hidden = self.trunk(x)
                increments, contacts = self.dynamics(hidden), self.contact(hidden)
        return self.apply_dynamics(state, increments), contacts.to(state.dtype)

    def architecture(self):
        arch = dict(
            joints=self.joints,
            context_dim=self.context_dim,
            hidden=self.hidden,
            contact_dim=self.contact_dim,
            statistics_mode=self.statistics_mode,
        )
        if (
            self.dynamics_mode != "local_increment"
            or self.wm_loss_mode != "delta_std"
            or self.activation != "silu"
            or self.scale_actions
        ):
            arch.update(
                dynamics_mode=self.dynamics_mode,
                wm_loss_mode=self.wm_loss_mode,
                dt=self.dt,
                substep_coeff=self.substep_coeff,
                activation=self.activation,
                nominal_root_pos=self.nominal_root_pos,
                nominal_root_ori=self.nominal_root_ori,
                nominal_joint_pos=self.nominal_joint_pos,
                nominal_joint_vel=self.nominal_joint_vel,
                scale_actions=self.scale_actions,
            )
        return arch


def contact_targets(window):
    feet = window['labels/feet_in_contact'].float()
    collision = (window['labels/self_collision_raw'] > 0).float().unsqueeze(-1)
    return torch.cat((feet, collision), -1)


def rollout_loss(model, window, contact_weight=0.1, return_groups=False):
    state = window['state'][:, 0]
    targets = contact_targets(window)
    mask = window.get('_mask')
    pred_states, pred_logits = [], []
    for t in range(window['action'].shape[1]):
        if mask is not None:
            state = torch.where(mask[:, t, None], state, window['state'][:, 0])
        state, logits = model(state, window['action'][:, t], window['context'][:, t])
        pred_states.append(state)
        pred_logits.append(logits)
    pred_states = torch.stack(pred_states, dim=1)
    pred_logits = torch.stack(pred_logits, dim=1)
    if return_groups:
        per_sample, group_mse = model.state_loss_and_groups(window['next_state'], pred_states, mask=mask)
    else:
        per_sample = model.state_loss(window['next_state'], pred_states)
        group_mse = None
    bce = nn.functional.binary_cross_entropy_with_logits(
        pred_logits, targets, reduction='none').mean(-1)
    if mask is not None:
        weight = mask.to(per_sample.dtype)
        physics = (per_sample * weight).mean()
        contacts = (bce * weight).mean()
    else:
        physics = per_sample.mean()
        contacts = bce.mean()
    total = physics + contact_weight * contacts
    if return_groups:
        stats = torch.cat((physics.unsqueeze(0), contacts.unsqueeze(0), group_mse)).detach()
        return total, stats
    return total, physics.detach(), contacts.detach()
