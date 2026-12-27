"""Flat command tracking and recovery curricula based on physical transitions."""
import torch
from supermimic.core.rotations import quat_apply_inverse, yaw_quat


class FlatSkills:
    def __init__(self, term, train_ids, mode):
        self.mode = mode
        self.train = torch.zeros_like(term.is_heading_env)
        self.train[train_ids] = True
        ranges = term.cfg.ranges
        lo, hi = ranges.lin_vel_x
        if not (lo < -.1 and hi > .1 and all(a < 0 < b for a, b in (ranges.lin_vel_y, ranges.ang_vel_z))):
            raise ValueError('Flat skills need bidirectional speed and turn ranges')
        # Normalized bins give forward and reverse motions equal coverage.
        new = term.vel_command_b.new_tensor
        self.lower = new([lo, lo*.5, lo*.25, .1, hi*.25, hi*.5])
        self.upper = new([lo*.5, lo*.25, -.1, hi*.25, hi*.5, hi])
        if min(-lo, hi) <= .4:
            raise ValueError('Flat skills require speed limits beyond +/-0.4 m/s')
        self.small = new([min(.20, -ranges.lin_vel_y[0], ranges.lin_vel_y[1]),
                          min(.25, -ranges.ang_vel_z[0], ranges.ang_vel_z[1])])
        self.counts = new([0., 0., 0.])
        self.error = torch.ones_like(self.lower)
        self.edges = self.lower[1:].clone()
        self.edges[2] = 0.

    def probabilities(self):
        # Retain half of the balanced distribution even when one bin is hard.
        return .5 / len(self.error) + .5 * self.error / self.error.sum()

    @torch.no_grad()
    def sample(self, term, ids):
        cmd = term.vel_command_b[ids]
        train = self.train[ids]
        u = torch.rand(len(ids), 5, device=ids.device)
        group = (u[:, 0] >= .2).long() + (u[:, 0] >= .4).long()
        self.counts.scatter_add_(0, group, train.float())
        special = train & (group != 2)
        if self.mode == 'mix':
            # Draw uniformly on the command interval minus the standing deadband.
            vx = self.lower[0] + u[:, 1] * (self.upper[-1] - self.lower[0] - .2)
            vx = torch.where(vx >= -.1, vx + .2, vx)
        else:
            idx = torch.searchsorted(self.probabilities().cumsum(0), u[:, 2].contiguous()).clamp_max(5)
            vx = self.lower[idx] + u[:, 1] * (self.upper[idx] - self.lower[idx])
        side_turn = (u[:, 3:] * 2 - 1) * self.small
        cmd[:, 0] = torch.where(special, vx, cmd[:, 0])
        cmd[:, 1:] = torch.where(special[:, None], side_turn * (group == 1)[:, None], cmd[:, 1:])
        term.vel_command_b[ids] = cmd
        term.is_heading_env[ids] &= ~special
        term.is_standing_env[ids] &= ~special

    @torch.no_grad()
    def observe(self, tr):
        task, state = tr.task, tr.next_state
        cmd = task['command']
        local = quat_apply_inverse(yaw_quat(state.root_quat_wxyz), state.root_lin_vel_w)
        err = ((local[:, :2] - cmd[:, :2]).square().sum(-1)
               + .25 * (state.root_ang_vel_w[:, 2] - cmd[:, 2]).square()).sqrt()
        good = (self.train & ~tr.terminated & ~tr.truncated & (cmd[:, 0].abs() > .1)
                & (task['recovery_counter'] == 0) & (tr.next_task['recovery_counter'] == 0)
                & torch.isfinite(err))
        idx = torch.bucketize(cmd[:, 0].contiguous(), self.edges)
        count = torch.zeros_like(self.error).scatter_add_(0, idx, good.float())
        total = torch.zeros_like(self.error).scatter_add_(0, idx, torch.where(good, err.clamp(.05, 2.), 0.))
        mean = torch.where(count > 0, total / count.clamp_min(1), self.error)
        self.error.lerp_(mean, .02)

    def metrics(self):
        mix = (self.counts / self.counts.sum().clamp_min(1)).tolist()
        result = dict(zip(('flat_straight', 'flat_correction', 'flat_random'), mix))
        if self.mode != 'mix':
            result.update({f'flat_speed_p{i}': p for i, p in enumerate(self.probabilities().tolist())})
        return result


class RecoverySkills:
    """Use five-second get-up outcomes independently of later locomotion returns."""

    def __init__(self, env, train_ids, bins, height):
        self.train = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.train[train_ids] = True
        self.height = height
        self.limit = round(5 / env.step_dt)
        self.stable = round(1 / env.step_dt)
        self.streak = torch.zeros_like(env.episode_length_buf)
        self.scored = torch.ones_like(self.train)  # ignore episodes already in progress
        self.best = torch.zeros_like(self.streak, dtype=torch.float)
        self.stats = self.best.new_zeros(3, bins)  # attempts, successes, difficulty sum
        self.probs = self.best.new_full((bins,), 1 / bins)
        self.steps = 0

    def refresh(self):
        # Shrink sparse estimates towards equal difficulty. Preserve the
        # original return-based distribution on half of the training resets.
        difficulty = (self.stats[2] + 2.) / (self.stats[0] + 4.)
        self.probs.copy_(difficulty / difficulty.sum())

    @torch.no_grad()
    def observe(self, env, tr):
        done = tr.terminated | tr.truncated
        pool = torch.where(done, env._finished_reset_pool, env._current_reset_pool)
        ids = torch.where(done, env._finished_reset_bin, env._current_reset_bin)
        ids = ids.clamp(0, self.stats.shape[1] - 1)
        age = tr.task['episode_step'] + 1
        self.scored &= age != 1
        active = self.train & (pool == 1) & ~self.scored
        s = tr.next_state
        up = 1 - 2 * s.root_quat_wxyz[:, 1:3].square().sum(1)
        z = s.root_pos[:, 2] / self.height
        upright = active & ~done & (z >= 1.) & (up >= .8660254)
        self.streak = torch.where(upright & (age > 1), self.streak + 1, upright.long())
        progress = (z.clamp(0, 1) * up.clamp(0, 1)).nan_to_num()
        self.best = torch.maximum(torch.where(age == 1, 0., self.best), progress)
        success = self.streak >= self.stable
        finish = active & (success | done | (age >= self.limit))
        self.scored |= finish
        # Partial credit separates difficult poses before the first successes.
        difficulty = torch.where(success, .1 + .2 * age / self.limit, 1. - .4 * self.best)
        self.stats.scatter_add_(1, ids.expand(3, -1),
                                torch.stack((finish.float(), (finish & success).float(), difficulty * finish)))
        self.steps += 1
        if self.steps % 100 == 0:
            self.refresh()
            self.stats.mul_(.98)

    def metrics(self):
        attempts, successes = self.stats[:2].sum(1).tolist()
        return dict(flat_getup_attempts_ema=attempts, flat_getup_success=successes/max(attempts, 1.),
                    flat_getup_max_focus=float(self.probs.max()) * len(self.probs))
