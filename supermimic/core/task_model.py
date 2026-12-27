"""SuperMimic task models for velocity and terrain-aware locomotion.

The original environment remains the reward/termination authority. Supervised
heads learn those signals and the next actor frame from real transitions; actor
updates differentiate imagined returns through the frozen learned model. Terrain
scans and gait phase remain in the actor history and dynamics conditioning.
"""
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .world_model import WorldModel, DYNAMICS_KEYS, contact_targets
from .normalization import RunningNorm
from .imagination import survival_weights, actor_extras
from .state import delta, integrate, unpack
from .p4 import TASK_KEYS
from supermimic.mdp.recovery import RecoveryHeads


TASK_MODEL_KEYS = DYNAMICS_KEYS + ['next_task/observation_history', 'reward',
                                  'terminated', 'truncated', 'next_task/recovery_counter']


def task_features(task, max_episode_steps):
    return torch.stack((task['recovery_enabled'].float(), task['recovery_counter']/250.,
                        task['episode_step']/max_episode_steps, task['command_time_left']/8.,
                        task['heading_target'].sin(), task['heading_target'].cos(),
                        task['is_heading_env'].float(), task['is_standing_env'].float()), -1)


def task_context(physics_context, history, task, max_episode_steps):
    return torch.cat((physics_context, history[..., -1, :], task_features(task, max_episode_steps)), -1)


class TaskWorldModel(WorldModel):
    replay_keys = TASK_MODEL_KEYS

    def __init__(self, *args, frame_dim, history_length=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame_dim, self.history_length = frame_dim, history_length
        self.task_head = nn.Linear(self.hidden[-1], frame_dim + 3)
        nn.init.zeros_(self.task_head.weight)
        nn.init.zeros_(self.task_head.bias)
        self.frame_norm = RunningNorm(frame_dim)
        self.reward_norm = RunningNorm(1)

    @torch.no_grad()
    def update_task_stats(self, next_history, reward, valid):
        frame = next_history[..., -1, :]
        if self.frame_norm.device_updates:
            self.frame_norm.update_device(frame, valid)
        else:
            self.frame_norm.update(frame[valid])
        self.reward_norm.update(reward.unsqueeze(-1))

    def predict(self, state, action, context):
        x = (self.inputs(state, action, context)-self.input_mean)/self.input_std
        dtype = getattr(self, 'mlp_dtype', None)
        with torch.autocast('cuda', dtype=dtype) if dtype is not None else nullcontext():
            hidden = self.trunk(x)
            increments, contacts, task = self.dynamics(hidden), self.contact(hidden), self.task_head(hidden)
        next_state = self.apply_dynamics(state, increments.float())
        task = task.float()
        frame = task[..., :self.frame_dim]*self.frame_norm.std()+self.frame_norm.mean
        reward = task[..., self.frame_dim]*self.reward_norm.std()[0]+self.reward_norm.mean[0]
        return next_state, contacts.float(), frame, reward, task[..., self.frame_dim+1], task[..., self.frame_dim+2]*250.

    def forward(self, state, action, context):
        return self.predict(state, action, context)[:2]

    def architecture(self):
        return dict(super().architecture(), frame_dim=self.frame_dim, history_length=self.history_length)


def task_rollout_loss(model, window, return_groups=False, scan_start=None, aux_weight=1.0):
    """Eight-step physics loss plus supervised observation/reward/survival heads.

    Observation targets at episode boundaries are excluded. Rewards and terminal
    flags remain valid on the terminal transition; truncation is not a death.
    When ``scan_start`` is provided (hybrid analytic AMP-Rough mode), only the
    exteroceptive ``height_scan`` slice is supervised with weight ``aux_weight``
    so unused black-box heads do not starve the physics trunk of capacity.
    """
    state = window['state'][:, 0]
    targets = contact_targets(window)
    mask = window.get('_mask', torch.ones_like(window['terminated']))
    pred_states, pred_logits, pred_frames, pred_rewards, pred_deaths, pred_counters = [], [], [], [], [], []
    for t in range(window['action'].shape[1]):
        state = torch.where(mask[:, t, None], state, window['state'][:, 0])
        state, logits, frame, reward, death, counter = model.predict(
            state, window['action'][:, t], window['context'][:, t])
        pred_states.append(state)
        pred_logits.append(logits)
        pred_frames.append(frame)
        pred_rewards.append(reward)
        pred_deaths.append(death)
        pred_counters.append(counter)
    pred_states, pred_logits, pred_frames, pred_rewards, pred_deaths, pred_counters = map(
        lambda xs: torch.stack(xs, dim=1),
        (pred_states, pred_logits, pred_frames, pred_rewards, pred_deaths, pred_counters),
    )
    weight = mask.float()
    if return_groups:
        per_sample, group_mse = model.state_loss_and_groups(window['next_state'], pred_states, mask=mask)
    else:
        per_sample = model.state_loss(window['next_state'], pred_states)
        group_mse = None
    p = (per_sample * weight).mean()
    c = (nn.functional.binary_cross_entropy_with_logits(
        pred_logits, targets, reduction='none').mean(-1) * weight).mean()
    observation_valid = (~(window['terminated'] | window['truncated'])).float() * weight
    if scan_start is not None:
        obs_error = (
            (pred_frames[..., scan_start:] - window['next_task/observation_history'][:, :, -1, scan_start:])
            / model.frame_norm.std()[scan_start:]
        ).square().mean(-1)
        a = ((obs_error * observation_valid).sum(dim=0) / observation_valid.sum(dim=0).clamp_min(1.0)).mean()
    else:
        obs_error = ((pred_frames - window['next_task/observation_history'][:, :, -1]) / model.frame_norm.std()).square().mean(-1)
        obs_loss = ((obs_error * observation_valid).sum(dim=0) / observation_valid.sum(dim=0).clamp_min(1.0)).mean()
        reward_error = ((pred_rewards - window['reward']) / model.reward_norm.std()[0]).square()
        death_loss = nn.functional.binary_cross_entropy_with_logits(pred_deaths, window['terminated'].float(), reduction='none')
        counter_error = ((pred_counters - window['next_task/recovery_counter']) / 250.0).square()
        a = obs_loss + ((reward_error + death_loss + counter_error) * weight).mean()
    total = p + 0.1 * c + aux_weight * a
    if return_groups:
        stats = torch.cat((p.unsqueeze(0), a.unsqueeze(0), group_mse)).detach()
        return total, stats
    return total, p.detach(), a.detach()


class TaskHeads:
    """Command evolution is analytic; task-specific survival is learned."""
    command = RecoveryHeads.command

    def __init__(self, env):
        self.dt = env.step_dt
        self.maximum = getattr(env.termination_manager, '_max_delay_steps', 0)
        self.max_episode_steps = env.max_episode_length
        command = env.command_manager.get_term('twist').cfg
        self.heading_stiffness = command.heading_control_stiffness
        self.yaw_range = command.ranges.ang_vel_z


class TaskImagination:
    def __init__(self, wm, actor, normalizer, critic, heads, amp=None, features=None,
                 compile=False, precision='bf16', horizon=32, gamma=.99, v_max=None,
                 compile_mode='default', activation_checkpointing=False, chunk_size=8,
                 analytic_heads=None, scan_max_distance=5.0, scan_center_idx=None, compile_chunk=1, graph_safe=False, clearance=None, screen=False):
        self.wm, self.actor, self.normalizer, self.critic = wm, actor, normalizer, critic
        self.heads, self.amp, self.features = heads, amp, features
        self.analytic_heads = analytic_heads
        self.scan_max_distance = float(scan_max_distance)
        self.scan_center_idx = scan_center_idx
        self.proprio_dim = analytic_heads.proprio_dim if analytic_heads is not None else 0
        self._pass_obs_context = bool(getattr(analytic_heads, 'joint_pos_biased', False)) if analytic_heads is not None else False
        self.precision, self.horizon, self.gamma, self.v_max = precision, horizon, gamma, v_max
        self.clearance, self.screen = clearance, screen
        self.compile_mode = compile_mode
        self.activation_checkpointing = bool(activation_checkpointing)
        self.graph_safe = graph_safe
        multi = compile and compile_chunk > 1
        self.chunk_size = compile_chunk if multi else max(1, int(chunk_size))
        self.phase_period = None
        wm.mlp_dtype = torch.bfloat16 if precision=='bf16' else None
        critic.mlp_dtype = wm.mlp_dtype
        if amp is not None:
            from .normalization import TensorAMPNormalizer
            amp.normalizer = TensorAMPNormalizer(amp.normalizer, amp.device)
        self.step = torch.compile(self._step, fullgraph=True, mode=compile_mode) if compile and not multi else self._step
        self.chunk_fn = (torch.compile(self._run_chunk, fullgraph=True, mode=compile_mode)
            if multi else self._run_chunk)
        if analytic_heads is not None:
            self.analytic_step = torch.compile(self._analytic_step, fullgraph=True, mode=compile_mode) if compile and not multi else self._analytic_step
            self.analytic_reward = torch.compile(self._analytic_reward, fullgraph=True, mode=compile_mode) if compile else self._analytic_reward
            self.analytic_chunk_fn = (torch.compile(self._run_analytic_chunk, fullgraph=True, mode=compile_mode)
                if multi else self._run_analytic_chunk)
        self.wm_loss = torch.compile(self._wm_loss, fullgraph=True, mode=compile_mode) if compile else self._wm_loss
        self.wm_loss_and_stats = torch.compile(self._wm_loss_and_stats, fullgraph=True, mode=compile_mode) if compile else self._wm_loss_and_stats
        self.style_reward = torch.compile(self._style_reward, fullgraph=True, mode=compile_mode) if compile and amp is not None else self._style_reward

    def _wm_loss(self, window):
        if self.analytic_heads is not None:
            return task_rollout_loss(self.wm, window, scan_start=self.proprio_dim, aux_weight=0.1)
        return task_rollout_loss(self.wm, window)

    def _wm_loss_and_stats(self, window):
        if self.analytic_heads is not None:
            return task_rollout_loss(self.wm, window, return_groups=True, scan_start=self.proprio_dim, aux_weight=0.1)
        return task_rollout_loss(self.wm, window, return_groups=True)

    def value_input(self, state, previous, context):
        return (self.wm.inputs(state, previous, context)-self.wm.input_mean)/self.wm.input_std

    def _step(self, state, history, previous, context, task):
        with torch.autocast('cuda', dtype=torch.bfloat16) if self.precision=='bf16' else nullcontext():
            action = self.actor(self.normalizer(history.flatten(1))).float()
        ns, _, frame, reward, death, counter = self.wm.predict(state, action, context)
        next_task = {**task, 'episode_step':task['episode_step']+1,
                     'command_time_left':task['command_time_left']-self.heads.dt,
                     'recovery_counter':counter}
        command = self.heads.command(ns, next_task)
        # Command and executed-action channels have exact semantics, even when
        # predicted terrain/proprioceptive observations are still inaccurate.
        frame = torch.cat((frame[:, :6], command, frame[:, 9:]), -1)
        # Height scans follow actions; the action offset is supplied by schema.
        action_start = self.action_start
        if self.phase_period is not None:
            angle=next_task['episode_step']*self.heads.dt/self.phase_period*(2*torch.pi)
            phase=torch.stack((angle.sin(),angle.cos()),-1)
            phase=torch.where(command.norm(dim=-1,keepdim=True)<.1,torch.zeros_like(phase),phase)
            frame=torch.cat((frame[:,:9],phase,frame[:,11:]),-1)
        frame = torch.cat((frame[:, :action_start], action, frame[:, action_start+action.shape[-1]:]), -1)
        history = torch.cat((history[:, 1:], frame[:, None]), 1)
        timeout = next_task['episode_step'] >= self.heads.max_episode_steps
        cont = torch.where(timeout, torch.zeros_like(death), torch.sigmoid(-death))
        return ns, history, action, next_task, reward.float(), cont.float()

    def _run_chunk(self, state, history, previous, physics_context, step_dummy, *task_vals):
        task = dict(zip(TASK_KEYS, task_vals, strict=True))
        values_c, rewards_c, conts_c, actions_c, states_c = [], [], [], [], []
        for _ in range(step_dummy.shape[0]):
            context = task_context(physics_context, history, task, self.heads.max_episode_steps)
            with torch.no_grad():
                values_c.append(self.value_input(state, previous, context))
            state, history, previous, task, reward, cont = self.step(state, history, previous, context, task)
            rewards_c.append(reward)
            conts_c.append(cont)
            actions_c.append(previous)
            states_c.append(state)
        stack = torch.stack
        return (
            state, history, previous, *(task[k] for k in TASK_KEYS),
            stack(values_c), stack(rewards_c), stack(conts_c), stack(actions_c), stack(states_c),
        )

    def _analytic_step(self, state, history, previous, physics_context, terrain_z, task, rand_u, context):
        command = self.analytic_heads.command(state, task)
        with torch.autocast('cuda', dtype=torch.bfloat16) if self.precision == 'bf16' else nullcontext():
            action = self.actor(self.normalizer(history.flatten(1))).float()
        ns, contact, frame, _, _, _ = self.wm.predict(state, action, context)
        pred_scan_raw = frame[:, self.proprio_dim:]
        pred_scan_center = pred_scan_raw[:, self.scan_center_idx].mean(dim=-1, keepdim=True)
        # Anchor terrain elevation to true initial ground height; allow terrain_z to evolve
        # only proportional to horizontal travel speed so in-place recovery never suffers
        # from stale height_scan predictions suppressing rel_height.
        pred_terrain_z = (ns[:, 2] - pred_scan_center.squeeze(-1) * self.scan_max_distance).detach()
        v_xy = ns[:, 7:9].norm(dim=-1).detach()
        max_dz = v_xy * self.analytic_heads.dt * 0.8
        next_terrain_z = terrain_z + (pred_terrain_z - terrain_z).clamp(-max_dz, max_dz)
        rel_height = ns[:, 2] - next_terrain_z
        # Preserve predicted 3D terrain relief while locking vertical clearance to rel_height.
        pred_scan = (
            pred_scan_raw - pred_scan_center + (rel_height / self.scan_max_distance).unsqueeze(-1)
        ).clamp(0.0, 1.0)
        next_task, delayed, _, timeout, cont = self.analytic_heads.advance(ns, task, rel_height=rel_height)
        next_command = self.analytic_heads.command(ns, next_task)
        if self._pass_obs_context:
            next_proprio = self.analytic_heads.noisy_observation(
                ns, action, next_command, rand_u=rand_u, context=physics_context
            )
        else:
            next_proprio = self.analytic_heads.noisy_observation(ns, action, next_command, rand_u=rand_u)
        next_frame = torch.cat((next_proprio, pred_scan), dim=-1)
        history = torch.cat((history[:, 1:], next_frame[:, None]), dim=1)
        return ns, history, action, next_terrain_z, next_task, command, delayed, timeout, cont, contact, rel_height

    def _run_analytic_chunk(self, state, history, previous, physics_context, terrain_z, rand_u_chunk, *task_vals):
        task = dict(zip(TASK_KEYS, task_vals, strict=True))
        values_c, states_c, actions_c, prevs_c, commands_c = [], [], [], [], []
        modes_c, timeouts_c, conts_c, contacts_c, rel_h_c = [], [], [], [], []
        for t in range(rand_u_chunk.shape[0]):
            context = task_context(physics_context, history, task, self.heads.max_episode_steps)
            with torch.no_grad():
                values_c.append(self.value_input(state, previous, context))
            ns, history, action, terrain_z, next_task, command, delayed, timeout, cont, contact, rel_h = self.analytic_step(
                state, history, previous, physics_context, terrain_z, task, rand_u_chunk[t], context
            )
            states_c.append(ns); actions_c.append(action); prevs_c.append(previous); commands_c.append(command)
            modes_c.append(delayed); timeouts_c.append(timeout); conts_c.append(cont)
            contacts_c.append(contact); rel_h_c.append(rel_h)
            state, previous, task = ns, action, next_task
        stack = torch.stack
        return (
            state, history, previous, terrain_z, *(task[k] for k in TASK_KEYS),
            stack(values_c), stack(states_c), stack(actions_c), stack(prevs_c), stack(commands_c),
            stack(modes_c), stack(timeouts_c), stack(conts_c), stack(contacts_c), stack(rel_h_c),
        )

    def _analytic_reward(self, states, actions, previous, commands, delayed, timeout, cont, contacts, rel_heights, reference, is_heading_env):
        from supermimic.mdp.amp import body_features
        h, b = actions.shape[:2]
        fk = self.analytic_heads.kin(unpack(states.flatten(0, 1)))
        feature = body_features(*fk, self.features.bodies, self.features.anchor).reshape(h + 1, b, -1)
        next_fk = tuple(x.reshape(h + 1, b, *x.shape[1:])[1:].flatten(0, 1) for x in fk)
        death = torch.where(timeout, torch.zeros_like(cont), 1.0 - cont)
        flat = lambda x: x.flatten(0, 1)
        terms = self.analytic_heads.reward_terms(
            flat(states[:-1]), flat(states[1:]), flat(actions), flat(previous), flat(commands),
            flat(delayed), flat(death), flat(contacts), kinematics=next_fk, rel_height=flat(rel_heights),
        )
        if getattr(self.analytic_heads, 'straight_tracking', False):
            terms['straight'] = -flat(self.analytic_heads.straight_cost(
                states, commands, delayed, reference, is_heading_env))
        with torch.autocast('cuda', dtype=torch.bfloat16) if self.precision == 'bf16' else nullcontext():
            reward, score = self.amp.reward(
                flat(feature[:-1]), flat(feature[1:]), self.analytic_heads.dt * sum(terms.values())
            )
        cost = None if self.clearance is None else self.clearance(next_fk, flat(delayed)).reshape(h, b)
        return reward.float().reshape(h, b), score.float().reshape(h, b), cost

    def _style_reward(self, states, rewards):
        from supermimic.mdp.amp import body_features
        h,b=rewards.shape
        # One FK over H+1 states supplies both endpoints of every AMP pair.
        features=body_features(*self.features.kin(unpack(states.flatten(0,1))),
                               self.features.bodies,self.features.anchor).reshape(h+1,b,-1)
        with torch.autocast('cuda', dtype=torch.bfloat16) if self.precision=='bf16' else nullcontext():
            reward,score=self.amp.reward(features[:-1].flatten(0,1),features[1:].flatten(0,1),rewards.flatten())
        return reward.float().reshape(h,b),score.float().reshape(h,b)

    def __call__(self, starts, *, screen_only=False):
        state, history = starts['state'][:, 0], starts['task/observation_history'][:, 0]
        previous = starts['task/previous_action'][:, 0]
        task = {k:starts['task/'+k][:, 0] for k in TASK_KEYS}
        dynamic_dim = history.shape[2] + 8
        physics_context = starts['context'][:, 0, :-dynamic_dim]
        n_task = len(TASK_KEYS)
        cat = lambda xs: xs[0] if len(xs) == 1 else torch.cat(xs, dim=0)

        if self.analytic_heads is not None:
            init_scan_h = history[:, -1, self.proprio_dim:][:, self.scan_center_idx].mean(dim=-1) * self.scan_max_distance
            terrain_z = (state[:, 2] - init_scan_h).detach()
            rand_u = torch.rand((self.horizon, len(state), self.proprio_dim), device=state.device, dtype=state.dtype)
            values_chunks, actions_chunks, prevs_chunks, commands_chunks = [], [], [], []
            modes_chunks, timeouts_chunks, conts_chunks, contacts_chunks, rel_h_chunks = [], [], [], [], []
            states_chunks = [state[None]]
            for s in range(0, self.horizon, self.chunk_size):
                e = min(s + self.chunk_size, self.horizon)
                args = (state, history, previous, physics_context, terrain_z, rand_u[s:e], *(task[k] for k in TASK_KEYS))
                if self.activation_checkpointing and torch.is_grad_enabled():
                    out = checkpoint(self.analytic_chunk_fn, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    out = self.analytic_chunk_fn(*args)
                state, history, previous, terrain_z = out[0], out[1], out[2], out[3]
                task = dict(zip(TASK_KEYS, out[4:4 + n_task], strict=True))
                off = 4 + n_task
                values_chunks.append(out[off])
                states_chunks.append(out[off + 1])
                actions_chunks.append(out[off + 2])
                prevs_chunks.append(out[off + 3])
                commands_chunks.append(out[off + 4])
                modes_chunks.append(out[off + 5])
                timeouts_chunks.append(out[off + 6])
                conts_chunks.append(out[off + 7])
                contacts_chunks.append(out[off + 8])
                rel_h_chunks.append(out[off + 9])
            context = task_context(physics_context, history, task, self.heads.max_episode_steps)
            terminal = self.value_input(state, previous, context)
            values_chunks.append(terminal.detach()[None])
            x = cat(values_chunks)
            if screen_only:
                from .scenario import imagined_risk
                return imagined_risk(cat(conts_chunks), cat(modes_chunks), cat(timeouts_chunks))
            states = cat(states_chunks)
            actions = cat(actions_chunks)
            prevs = cat(prevs_chunks)
            commands = cat(commands_chunks)
            modes = cat(modes_chunks)
            timeouts = cat(timeouts_chunks)
            cont = cat(conts_chunks)
            contacts = cat(contacts_chunks)
            rel_heights = cat(rel_h_chunks)
            rewards, scores, cost = self.analytic_reward(
                states, actions, prevs, commands, modes, timeouts, cont, contacts, rel_heights,
                starts['task/heading_target'][:, 0], starts['task/is_heading_env'][:, 0]
            )
            alive = survival_weights(cont, self.graph_safe)
            weights = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
            discounts = self.gamma**torch.arange(self.horizon, device=state.device, dtype=state.dtype)[:, None]
            total = (discounts * weights * rewards).sum(0)
            value = self.critic(terminal)
            if self.v_max is not None:
                value = value.clamp(min=-self.v_max, max=self.v_max)
            objective = total + self.gamma**self.horizon * alive[-1] * value
            objective, extra = actor_extras(
                objective, discounts, weights, cost, self.screen, cont, modes, timeouts)
            return dict(**extra,
                objective=objective.mean(), task_return=total.mean(), critic_inputs=x,
                rewards=rewards, continuations=cont, imagined_actions=actions.detach(),
                recovery_mode_fraction=modes.float().mean(), style_score=scores.mean(),
            )

        step_pool = torch.empty(min(self.chunk_size, self.horizon), device=state.device, dtype=state.dtype)
        values_chunks, rewards_chunks, conts_chunks, actions_chunks = [], [], [], []
        states_chunks = [state[None]]
        for s in range(0, self.horizon, self.chunk_size):
            c_len = min(self.chunk_size, self.horizon - s)
            args = (state, history, previous, physics_context, step_pool[:c_len], *(task[k] for k in TASK_KEYS))
            if self.activation_checkpointing and torch.is_grad_enabled():
                out = checkpoint(self.chunk_fn, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                out = self.chunk_fn(*args)
            state, history, previous = out[0], out[1], out[2]
            task = dict(zip(TASK_KEYS, out[3:3+n_task], strict=True))
            off = 3 + n_task
            values_chunks.append(out[off])
            rewards_chunks.append(out[off+1])
            conts_chunks.append(out[off+2])
            actions_chunks.append(out[off+3])
            states_chunks.append(out[off+4])
        context = task_context(physics_context, history, task, self.heads.max_episode_steps)
        terminal = self.value_input(state, previous, context)
        values_chunks.append(terminal.detach()[None])
        x = cat(values_chunks)
        rewards = cat(rewards_chunks)
        cont = cat(conts_chunks)
        actions = cat(actions_chunks)
        states = cat(states_chunks)
        if self.amp is not None:
            rewards,scores=self.style_reward(states,rewards)
        else:
            scores=torch.zeros_like(rewards)
        alive = survival_weights(cont, self.graph_safe)
        weights = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
        discounts = self.gamma**torch.arange(self.horizon, device=state.device)[:, None]
        total = (discounts*weights*rewards).sum(0)
        value = self.critic(terminal)
        if self.v_max is not None:
            value = value.clamp(min=-self.v_max, max=self.v_max)
        objective = total+self.gamma**self.horizon*alive[-1]*value
        return dict(objective=objective.mean(), task_return=total.mean(), critic_inputs=x,
                    rewards=rewards, continuations=cont, imagined_actions=actions.detach(),
                    recovery_mode_fraction=task['recovery_enabled'].float().mean(), style_score=scores.mean())
