import contextlib
import io
import unittest
from types import SimpleNamespace

import torch

from src.tasks.amp_loco.mdp.rewards import angular_tracking_reward, track_anchor_angular_velocity
from supermimic.train_fast import arguments


class YawRewardTests(unittest.TestCase):
    def test_yaw_only_and_commanded_turn(self):
        rates = torch.tensor([[.2, .1, 0.], [.2, .1, .5], [.2, .1, -.5]], requires_grad=True)
        command = torch.tensor([[0., 0., 0.], [0., 0., .5], [0., 0., 0.]])
        data = SimpleNamespace(body_link_ang_vel_w=rates[:, None],
                               body_link_quat_w=torch.tensor([1., 0., 0., 0.]).expand(3, 1, 4))
        env = SimpleNamespace(scene={'robot': SimpleNamespace(data=data)},
                              command_manager=SimpleNamespace(get_command=lambda name: command))
        args = dict(env=env, std=3.14, command_name='twist', anchor_cfg=SimpleNamespace(body_ids=[0]))
        original = track_anchor_angular_velocity(**args)
        expected = torch.exp(-(rates - command).square().sum(1) / 3.14**2)
        torch.testing.assert_close(original, expected)
        tuned = track_anchor_angular_velocity(**args, yaw_rate_std=.5)
        torch.testing.assert_close(tuned[:2], original[:2])
        torch.testing.assert_close(tuned[2], tuned[0] * torch.exp(torch.tensor(-1.)))
        tuned.sum().backward()
        self.assertGreater(rates.grad[2, 2], 0.)
        torch.testing.assert_close(rates.grad[:2, 2], torch.zeros(2))

    def test_compiled_reward(self):
        f = torch.compile(angular_tracking_reward, backend='eager', fullgraph=True)
        yaw, tilt = torch.rand(8), torch.rand(8)
        torch.testing.assert_close(f(yaw, tilt, 3.14, .5), torch.exp(-yaw / .25 - tilt / 3.14**2))

    def test_cli(self):
        args = ['--output', 'unused', '--task', 'EngineAI-T800-AMP-Flat']
        self.assertEqual(arguments(args)[0].yaw_rate_std, 0.)
        self.assertEqual(arguments(args + ['--yaw-rate-std=.5'])[0].yaw_rate_std, .5)
        for value in ['-1', 'nan', 'inf']:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                arguments(args + ['--yaw-rate-std=' + value])


class StraightTrackingTests(unittest.TestCase):
    def test_reference_after_reset_refresh_and_recovery(self):
        from supermimic.adapters.mjlab import CaptureEnv
        from src.tasks.amp_loco.mdp.rewards import straight_command_mask
        term = SimpleNamespace(command_counter=torch.ones(4, dtype=torch.long),
                               heading_target=torch.zeros(4),
                               is_heading_env=torch.tensor([False, False, False, True]),
                               command=torch.tensor([[1., 0., 0.]]).repeat(4, 1),
                               robot=SimpleNamespace(data=SimpleNamespace(heading_w=torch.ones(4))))
        env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: term),
                              episode_length_buf=torch.zeros(4), _straight_mask=straight_command_mask,
                              termination_manager=SimpleNamespace(_delay_counters=torch.zeros(4)),
                              _straight_counter=torch.full((4,), -1))
        CaptureEnv._refresh_straight_reference(env)
        torch.testing.assert_close(term.heading_target, torch.tensor([1., 1., 1., 0.]))
        env.episode_length_buf += 1
        term.robot.data.heading_w.fill_(2.)
        term.command_counter[1] += 1
        env.termination_manager._delay_counters[2] = 1
        CaptureEnv._refresh_straight_reference(env)
        torch.testing.assert_close(term.heading_target, torch.tensor([1., 2., 2., 0.]))

    def test_straight_only_and_independent_weights(self):
        from src.tasks.amp_loco.mdp.rewards import straight_tracking_cost
        cmd = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., .2, 0.], [1., 0., .1],
                            [0., 0., 0.], [1., 0., 0.]])
        heading_mode = torch.arange(len(cmd)) == 5
        reference = torch.full((6,), torch.pi/2)
        velocity = torch.tensor([.2, 1., 0.]).repeat(6, 1).requires_grad_()
        yaw = (reference + .1).requires_grad_()
        zeros = torch.zeros_like(yaw)
        quat = torch.stack([(yaw/2).cos(), zeros, zeros, (yaw/2).sin()], -1)
        def cost(a, b):
            return straight_tracking_cost(cmd, quat, velocity, reference, heading_mode, a, b)
        torch.testing.assert_close(cost(0., 0.), zeros)
        torch.testing.assert_close(cost(.5, .25), cost(.5, 0.) + cost(0., .25))
        self.assertTrue((cost(.5, .25)[:2] > 0).all())
        torch.testing.assert_close(cost(.5, .25)[2:], zeros[2:])
        cost(.5, .25).sum().backward()
        self.assertGreater(yaw.grad[0], 0.)
        self.assertGreater(velocity.grad[0, 0], 0.)
        self.assertAlmostEqual(velocity.grad[0, 1].item(), 0., places=6)

    def test_rollout_carries_reference_and_rebases_after_delay(self):
        from src.tasks.amp_loco.mdp.rewards import straight_tracking_cost
        from supermimic.mdp.recovery import RecoveryHeads
        heads = SimpleNamespace(straight_tracking_cost=straight_tracking_cost,
                                heading_hold_weight=1., straight_lateral_weight=0.)
        states = torch.zeros(5, 1, 10)
        angle = torch.tensor([0., -torch.pi+.01, 1., 1., 1.2])
        states[:, 0, 3] = (angle/2).cos()
        states[:, 0, 6] = (angle/2).sin()
        cmd = torch.tensor([1., 0., 0.]).expand(4, 1, 3)
        delayed = torch.tensor([[False], [True], [False], [False]])
        cost = RecoveryHeads.straight_cost(heads, states, cmd, delayed,
                                           torch.tensor([torch.pi-.01]), torch.tensor([False]))
        self.assertLess(cost[0], .01)
        torch.testing.assert_close(cost[1:3], torch.zeros(2, 1))
        self.assertGreater(cost[3], .2)

    def test_native_and_imagined_cost_agree(self):
        from src.tasks.amp_loco.mdp.rewards import straight_tracking_cost, track_anchor_linear_velocity
        from supermimic.mdp.recovery import RecoveryHeads
        command = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]])
        term = SimpleNamespace(heading_target=torch.tensor([.15, -.15, .15]),
                               is_heading_env=torch.zeros(3, dtype=torch.bool))
        delayed = torch.tensor([False, False, True])
        quat = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
        vel = command.clone()
        data = SimpleNamespace(body_link_quat_w=quat[:, None], body_link_lin_vel_w=vel[:, None],
                               root_link_quat_w=quat, root_link_lin_vel_w=vel)
        env = SimpleNamespace(scene={'robot': SimpleNamespace(data=data)},
                              command_manager=SimpleNamespace(get_command=lambda name: command,
                                                              get_term=lambda name: term),
                              termination_manager=SimpleNamespace(_delay_env_mask=delayed,
                                                                  _delay_counters=delayed.long()))
        kwargs = dict(env=env, std=1., command_name='twist', mask_delay=True,
                      delay_env_rew_ratio=0., anchor_cfg=SimpleNamespace(body_ids=[0]))
        weights = dict(heading_hold_weight=.5, straight_lateral_weight=.25)
        native = track_anchor_linear_velocity(**kwargs) - track_anchor_linear_velocity(**kwargs, **weights)
        states = torch.cat([torch.zeros(3, 3), quat, vel], -1).repeat(2, 1, 1)
        heads = SimpleNamespace(straight_tracking_cost=straight_tracking_cost, **weights)
        imagined = RecoveryHeads.straight_cost(heads, states, command[None], delayed[None],
                                               term.heading_target, term.is_heading_env)
        torch.testing.assert_close(native, imagined[0])
        self.assertEqual(native[2], 0.)
        self.assertGreater(native[0], 0.)
