"""Optional feedback upstream of the unmodified policy observation history."""
import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from supermimic.straight import StraightHold


class StraightCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return StraightCommand(self, env)


class StraightCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.hold = StraightHold(torch)
        self.request = torch.zeros_like(self.vel_command_b)
        self.fresh = torch.ones_like(self.is_heading_env)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.request[env_ids] = self.vel_command_b[env_ids]
        self.fresh[env_ids] = True

    def _update_command(self):
        self.vel_command_b.copy_(self.request)
        super()._update_command()
        robot = self.robot.data
        enabled = ~self.is_heading_env & ~self.is_standing_env
        counters = getattr(self._env.termination_manager, '_delay_counters', None)
        if counters is not None:
            enabled &= counters == 0
        self.vel_command_b.copy_(self.hold(
            self.vel_command_b, robot.root_link_pos_w[:, :2], robot.heading_w,
            reset=self.fresh, enabled=enabled))
        self.fresh.zero_()


class StraightPracticeCfg(UniformVelocityCommandCfg):
    """Training uses raw velocity requests, with no feedback controller."""

    def build(self, env):
        return StraightPractice(self, env)


class StraightPractice(UniformVelocityCommand):
    train_mask = None
    skills = None

    def enable(self, train_ids, share):
        self.train_mask = torch.zeros_like(self.is_heading_env)
        self.train_mask[train_ids] = True
        self.share = share

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.skills is not None:
            self.skills.sample(self, env_ids)
            return
        if self.train_mask is None:
            return
        # Keep the original longitudinal speed distribution. Explicit scenario
        # resets are applied afterwards, so targeted turns retain their targets.
        eligible = (self.train_mask[env_ids] & ~self.is_heading_env[env_ids]
                    & ~self.is_standing_env[env_ids] & (self.vel_command_b[env_ids, 0].abs() > .1))
        selected = eligible & (torch.rand_like(self.vel_command_b[env_ids, 0]) < self.share)
        self.vel_command_b[env_ids, 1:] = torch.where(
            selected[:, None], 0., self.vel_command_b[env_ids, 1:])
