"""Physical practice and independent WM probes for AMP scene review."""
import torch

from .p4 import START_KEYS


def command_catalog(term, device):
    """Representative signed commands and rest, limited to the task's ranges."""
    r = term.cfg.ranges
    ranges = (r.lin_vel_x, r.lin_vel_y, r.ang_vel_z)
    if any(not lo <= 0 <= hi for lo, hi in ranges):
        raise ValueError('Scenario commands require velocity ranges containing zero')
    commands = torch.zeros(7, 3, device=device)
    for i, (lo, hi) in enumerate(ranges):
        commands[2*i, i] = .75 * hi
        commands[2*i+1, i] = .75 * lo
    valid = commands.abs().amax(1) >= .1
    valid[-1] = term.cfg.rel_standing_envs > 0
    if not valid.any():
        raise ValueError('No feasible scenario commands')
    return commands, valid


class ScenarioResets:
    """Temporarily substitute a training tile and command, preserving native progress."""

    def __init__(self, env, review, share):
        self.review = review
        self.share = share
        self.term = env.command_manager.get_term('twist')
        self.commands, valid = command_catalog(self.term, env.device)
        self.train = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.train[review.ids] = True
        self.active = torch.zeros_like(self.train)
        self.target = torch.full_like(review.flat, -1)
        self.wm_fraction = review.stats.new_zeros(())
        self.actor_fraction = review.stats.new_zeros(())
        self.totals = torch.zeros(3, device=env.device)
        self.enabled = valid.repeat(review.stats.shape[1] // 21)
        if review.terrain is not None:
            t = review.terrain
            self.level = t.terrain_levels.clone()
            self.column = t.terrain_types.clone()
            bands = torch.arange(len(self.enabled), device=env.device) // 7 % 3
            self.lo = (bands * review.rows + 2) // 3
            self.width = ((bands + 1) * review.rows + 2) // 3 - self.lo
            self.enabled &= self.width > 0

    @torch.no_grad()
    def prepare(self, ids, delay_mask):
        """Called after terrain curriculum and before motion reset writes the pose."""
        t = self.review.terrain
        prev = self.active[ids]
        eligible = self.train[ids]
        chosen = eligible & (torch.rand(len(ids), device=ids.device) < self.share)
        self.active[ids] = chosen
        weights = self.review.weights.view(-1, 3)
        # Delayed environments start from recovery frames, then may enter phase 2.
        pool = torch.stack((weights[:, 0], weights[:, 1:].amax(1)))
        cdf = (pool * self.enabled).cumsum(1)
        u = torch.rand(2, len(ids), device=ids.device) * cdf[:, -1:]
        samples = torch.searchsorted(cdf, u, right=True).clamp_max(cdf.shape[1] - 1)
        recovery = delay_mask[ids] if delay_mask is not None else torch.zeros_like(chosen)
        idx = torch.where(recovery, samples[1], samples[0])
        self.target[ids] = torch.where(chosen, idx, -1)
        if t is not None:
            # Discard promotions/demotions earned during the temporary episode.
            level = torch.where(prev, self.level[ids], t.terrain_levels[ids])
            column = torch.where(prev, self.column[ids], t.terrain_types[ids])
            self.level[ids], self.column[ids] = level, column
            draw = self.lo[idx] + (torch.rand_like(idx, dtype=torch.float32) * self.width[idx]).long()
            level = torch.where(chosen, draw, level)
            column = torch.where(chosen, idx // 21, column)
            t.terrain_levels[ids], t.terrain_types[ids] = level, column
            t.env_origins[ids] = t.terrain_origins[level, column]
        self.totals[0] += eligible.sum()
        self.totals[1] += chosen.sum()

    def apply_command(self, ids):
        """Run after the command manager reset, before the first observation."""
        active = self.active[ids]
        direction = self.target[ids] % 7
        term = self.term
        term.vel_command_b[ids] = torch.where(active[:, None], self.commands[direction], term.vel_command_b[ids])
        term.is_heading_env[ids] &= ~active
        term.is_standing_env[ids] = torch.where(active, direction == 6, term.is_standing_env[ids])


class ScenarioBank:
    """One real snapshot per terrain and phase, retained across replay eviction."""

    def __init__(self, env, review, batch):
        self.batch = batch
        self.commands, valid = command_catalog(env.command_manager.get_term('twist'), env.device)
        self.directions = valid.nonzero().flatten()
        self.filled = torch.zeros(review.stats.shape[1] // 7, device=env.device, dtype=torch.bool)
        self.data = {}
        self.exam = torch.zeros_like(review.stats[0])
        self.cursor = 0
        self.screened = review.stats.new_zeros(())
        self.max_steps = env.max_episode_length
        names = env.observation_manager._group_obs_term_names['actor']
        sizes = env.observation_manager._group_obs_term_dim['actor']
        history = env.cfg.observations['actor'].history_length
        self.offset = sum(int(torch.Size(d).numel()) for d in sizes[:names.index('command')]) // history

    @torch.no_grad()
    def refresh(self, replay, train_ids, horizon):
        valid, envs = replay._valid_mask(1, train_ids)
        rows = replay.rows(torch.arange(replay.size, device=replay.device))
        idx = rows[:, None], envs[None, :]
        scene = replay.storage['task/scene'][idx]
        slot = scene // 21 * 3 + scene % 3
        valid = valid & (replay.storage['task/episode_step'][idx] + horizon < self.max_steps)
        # Choose the most recent eligible snapshot per slot. An empty slot
        # remains available from the previous scan, even after ring wrap.
        order = torch.arange(slot.numel(), device=slot.device)
        latest = order.new_full(self.filled.shape, -1)
        latest.scatter_reduce_(0, slot.flatten(), torch.where(valid.flatten(), order, -1), 'amax')
        found = (latest >= 0).nonzero().flatten()
        flat = latest[found]
        starts = replay.gather(flat // len(envs), envs[flat % len(envs)], 1, START_KEYS)
        for key in START_KEYS:
            value = starts[key]
            if key not in self.data:
                self.data[key] = value.new_zeros(len(self.filled), *value.shape[1:])
            self.data[key][found] = value
        self.filled[found] = True

    @torch.no_grad()
    def preview(self, engine):
        slots = self.filled.nonzero().flatten()
        if not len(slots):
            return
        total = len(slots) * len(self.directions)
        count = min(self.batch, total)
        order = (torch.arange(count, device=slots.device) + self.cursor) % total
        self.cursor = (self.cursor + count) % total
        slot = slots[order % len(slots)]
        direction = self.directions[order // len(slots)]
        scene = slot // 3 * 21 + direction * 3 + slot % 3
        starts = {k: v[slot] for k, v in self.data.items()}
        # Simulate a new command at the current frame, retaining past measurements.
        cmd = self.commands[direction]
        starts['task/command'][:, 0] = cmd
        starts['task/is_heading_env'].zero_()
        starts['task/is_standing_env'][:, 0] = direction == 6
        starts['task/command_time_left'].fill_(engine.horizon * engine.heads.dt + 1.)
        starts['task/observation_history'][:, 0, -1, self.offset:self.offset+3] = cmd
        risk = engine(starts, screen_only=True)
        self.exam.mul_(.95)
        self.exam[scene] = risk
        self.screened += count

    def state_dict(self):
        return dict(data=self.data, filled=self.filled, exam=self.exam,
                    cursor=self.cursor, screened=self.screened)

    def load_state_dict(self, state):
        self.data = {k: v.to(self.filled.device) for k, v in state['data'].items()}
        self.filled.copy_(state['filled'])
        self.exam.copy_(state['exam'])
        self.cursor = state['cursor']
        self.screened.fill_(float(state['screened']))
