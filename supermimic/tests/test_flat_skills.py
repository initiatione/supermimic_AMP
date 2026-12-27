import unittest
from types import SimpleNamespace as NS
import torch
from supermimic.core.flat_skills import FlatSkills


class SkillTests(unittest.TestCase):
    def make(self, mode):
        n = 30000
        r = NS(lin_vel_x=(-1.5, 3.), lin_vel_y=(-1., 1.), ang_vel_z=(-1.5, 1.5))
        term = NS(cfg=NS(ranges=r), vel_command_b=torch.ones(n+1, 3),
                  is_heading_env=torch.ones(n+1, dtype=torch.bool),
                  is_standing_env=torch.zeros(n+1, dtype=torch.bool))
        return term, FlatSkills(term, torch.arange(n), mode)

    def test_mixture(self):
        for mode in ('mix', 'balanced', 'tracking'):
            torch.manual_seed(11)
            term, skills = self.make(mode)
            skills.sample(term, torch.arange(len(term.vel_command_b)))
            self.assertTrue(term.is_heading_env[-1])
            torch.testing.assert_close(term.vel_command_b[-1], torch.ones(3))
            torch.testing.assert_close(skills.counts / skills.counts.sum(),
                                       torch.tensor([.2, .2, .6]), atol=.015, rtol=0.)
            cmd = term.vel_command_b[~term.is_heading_env]
            self.assertTrue((cmd[:, 1:].abs() <= torch.tensor([.2, .25])).all())
            self.assertEqual((cmd[:, 1:] == 0).all(1).sum(), skills.counts[0])
            if mode != 'mix':
                count = torch.bucketize(cmd[:, 0].contiguous(), skills.edges).bincount()
                self.assertTrue((count / len(cmd) - 1/6).abs().max() < .02)

    def test_tracking_and_masks(self):
        term, skills = self.make('tracking')
        n = len(term.is_heading_env)
        cmd = torch.zeros(n, 3)
        cmd[0, 0] = 2.
        cmd[1:, 0] = -1.
        task = dict(command=cmd, recovery_counter=torch.ones(n))
        task['recovery_counter'][[0, -1]] = 0
        state = NS(root_quat_wxyz=torch.tensor([[1., 0., 0., 0.]]).expand(n, -1),
                   root_lin_vel_w=torch.zeros_like(cmd), root_ang_vel_w=torch.zeros_like(cmd))
        done = torch.zeros(n, dtype=torch.bool)
        tr = NS(task=task, next_task=task, next_state=state, terminated=done, truncated=done)
        skills.observe(tr)
        self.assertGreater(skills.error[-1], 1.)
        torch.testing.assert_close(skills.error[:-1], torch.ones(5))
        self.assertGreater(skills.probabilities()[-1], 1/6)

    def test_getup_outcome_once_per_training_reset(self):
        from supermimic.core.flat_skills import RecoverySkills
        env = NS(num_envs=5, device='cpu', step_dt=.5, episode_length_buf=torch.zeros(5, dtype=torch.long),
                 _current_reset_pool=torch.tensor([1, 1, 0, 1, 0]),
                 _current_reset_bin=torch.tensor([0, 1, 0, 0, 0]),
                 _finished_reset_pool=torch.ones(5, dtype=torch.long),
                 _finished_reset_bin=torch.full((5,), 2))
        skills = RecoverySkills(env, torch.tensor([0, 1, 2, 4]), 3, .8)
        state = NS(root_pos=torch.ones(5, 3), root_quat_wxyz=torch.eye(4)[[0, 1, 0, 0, 0]])
        tr = NS(next_state=state, task={'episode_step': env.episode_length_buf},
                terminated=torch.tensor([False]*4+[True]), truncated=torch.zeros(5, dtype=torch.bool))
        for step in range(12):
            env.episode_length_buf.fill_(step)
            skills.observe(env, tr)
            tr.terminated.zero_()
        skills.refresh()
        torch.testing.assert_close(skills.stats[0], torch.ones(3))
        torch.testing.assert_close(skills.stats[1], torch.tensor([1., 0., 0.]))
        self.assertGreater(skills.probs[1], skills.probs[0])
        for step in range(2):
            env.episode_length_buf.fill_(step)
            skills.observe(env, tr)
        self.assertEqual(skills.stats[1, 0], 2)

    def test_recovery_time_and_late_fall(self):
        import numpy as np
        from supermimic.evaluation.flat_skills import score, REPEATS, COMMANDS
        cmd = np.repeat(COMMANDS, REPEATS, axis=0)
        rows = np.zeros((200, len(cmd) + 3, 7))
        rows[:, :len(cmd), :3] = cmd
        rows[20:, -3:, 4:6] = 1.
        rows[100, -2, 6] = 1.
        rows[29, -1, 6] = 1.
        metrics = score(rows, .1)
        self.assertEqual(metrics['tracking'], 1.)
        self.assertEqual(metrics['recovery'], 2/3)
        self.assertEqual(metrics['recovery_by_3s'], 2/3)
        self.assertEqual(metrics['recovery_held_20s'], 1/3)
        self.assertAlmostEqual(metrics['getup_seconds_capped'], 11/3)
        self.assertTrue(metrics['qualified'])
