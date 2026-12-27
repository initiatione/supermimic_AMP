import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import mujoco
import torch

from supermimic.core.p4 import sample_starts
from supermimic.core.replay import SequenceReplay
from supermimic.core.scenario import ScenarioReview, imagined_risk
from supermimic.mdp.clearance import LegClearance, segment_distance
from supermimic.tests.test_task_model import fixture


class ScenarioTests(unittest.TestCase):
    def test_geometry_and_gradient(self):
        for robot, name in [('unitree_g1', 'g1'), ('t800', 't800')]:
            path = Path(__file__).resolve().parents[2] / 'src/assets/robots' / robot / 'xmls' / (name + '.xml')
            model = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            feet = [int(model.site(side + '_foot').bodyid[0]) for side in ('left', 'right')]
            barrier = LegClearance(model, range(model.nbody), feet, 'cpu', .2, 1., .25)
            pos = torch.tensor(data.xpos, dtype=torch.float32).repeat(2, 1, 1).requires_grad_()
            rot = torch.tensor(data.xquat, dtype=torch.float32).repeat(2, 1, 1)
            cost = barrier((pos, rot), torch.tensor([False, True]))
            self.assertGreater(cost[0].item(), 0)
            torch.testing.assert_close(cost[0], 4 * cost[1])
            cost.sum().backward()
            self.assertTrue(torch.isfinite(pos.grad).all())
            self.assertGreater(pos.grad.abs().sum(), 0)
            compiled = torch.compile(barrier.gap, fullgraph=True, backend='eager')
            torch.testing.assert_close(compiled(pos, rot), barrier.gap(pos, rot))

    def test_segment_distance(self):
        a = torch.tensor([[[0., 0, 0], [1, 0, 0]]]).expand(4, -1, -1)
        b = torch.tensor([[[.5, 1, 0], [.5, 1, 0]], [[.5, -1, 0], [.5, 1, 0]],
                          [[0, 1, 0], [1, 1, 0]], [[2, 0, 0], [3, 0, 0]]])
        torch.testing.assert_close(segment_distance(a, b), torch.tensor([1., 0., 1., 1.]))

    def test_timeout_and_holdout(self):
        env = NS(num_envs=4, device='cpu', scene=NS(terrain=None))
        review = ScenarioReview(env, [0, 1, 2], .5)
        task = dict(command=torch.eye(4, 3), recovery_enabled=torch.ones(4, dtype=torch.bool),
                    recovery_counter=torch.zeros(4, dtype=torch.long))
        review.observe(review.terrain_bin(), NS(task=task, terminated=torch.tensor([True, False, False, True]),
                                              truncated=torch.tensor([False, True, False, False])))
        self.assertEqual(review.stats[0].sum(), 1)
        self.assertEqual(review.stats[1].sum(), 3)
        self.assertEqual(review.stats[1, task['scene'][3]], 0)
        timeout = torch.tensor([[False, False], [True, False]])
        risk = imagined_risk(torch.tensor([[1., 1.], [0., 0.]]), timeout, timeout)
        torch.testing.assert_close(risk, torch.tensor([0., 1.]))
        review.screen(task['scene'][:2], risk)
        self.assertTrue(torch.isfinite(review.priority(8)).all())

    def test_prioritized_replay(self):
        torch.manual_seed(123)
        review = ScenarioReview(NS(num_envs=4, device='cpu', scene=NS(terrain=None)), [0, 1, 2], .5)
        _, _, starts = fixture()
        values = {k:v[:, 0] for k, v in starts.items()}
        values.update(action=torch.zeros(4,29), next_state=values['state'],
                      terminated=torch.zeros(4,dtype=torch.bool), truncated=torch.zeros(4,dtype=torch.bool),
                      dynamics_valid=torch.ones(4,dtype=torch.bool), episode_id=torch.zeros(4,dtype=torch.long))
        values['task/scene'] = torch.arange(4)
        values['task/recovery_enabled'][2] = True
        replay = SequenceReplay(2, 4)
        replay.add_values(values)
        review.stats[1].fill_(1e5)
        review.stats[0, 1] = 1e4
        out = sample_starts(replay, [0, 1, 2], NS(dt=.02), 1000, 8, review)
        self.assertTrue((out['_env_ids'] < 3).all())
        self.assertEqual(out['task/recovery_enabled'].sum(), 400)
        self.assertGreater((out['_env_ids'] == 1).sum(), 380)
        torch.testing.assert_close(out['_env_ids'], out['task/scene'][:, 0])

    def test_actor_only_cost(self):
        from supermimic.core.imagination import actor_extras
        returns = torch.tensor([4., 3.], requires_grad=True)
        weights = torch.tensor([[1., 1.], [.5, 0.]], requires_grad=True)
        cost = torch.ones_like(weights, requires_grad=True)
        obj, logs = actor_extras(returns, torch.ones(2, 1), weights, cost, False, None, None, None)
        torch.testing.assert_close(obj, torch.tensor([2.5, 2.]))
        torch.testing.assert_close(returns, torch.tensor([4., 3.]))
        self.assertFalse(logs['clearance_cost'].requires_grad)
        obj.sum().backward()
        torch.testing.assert_close(cost.grad, -weights)
        self.assertIsNone(weights.grad)

    def test_cli_ablation(self):
        import src.tasks
        from scripts.train import TrainConfig
        from supermimic.cli import build_arguments
        from supermimic.train_fast import arguments
        for task in ('Unitree-G1-AMP-Flat', 'EngineAI-T800-AMP-Rough'):
            cfg = TrainConfig.from_task(task)
            for weight, share, wm, reset in ((0., 0., 0., 0.), (1., 0., 0., 0.),
                    (0., .5, 0., 0.), (0., 0., .2, 0.), (0., 0., 0., .15), (1., .5, .2, .15)):
                cfg.supermimic.clearance_weight = weight
                cfg.supermimic.review_share = share
                cfg.supermimic.wm_review_share = wm
                cfg.supermimic.reset_review_share = reset
                every = 50 if wm or reset else 0
                cfg.supermimic.scenario_screen_every = every
                cfg.supermimic.scenario_screen_batch = 48
                cfg.supermimic.wm_switch_update = 3000
                cfg.supermimic.wm_late_batches = 6
                args, _ = arguments(build_arguments(task, cfg, Path('/tmp/cli-only'), 'cuda:0'))
                self.assertEqual((args.clearance_weight, args.review_share), (weight, share))
                self.assertEqual((args.wm_review_share, args.reset_review_share), (wm, reset))
                self.assertEqual((args.scenario_screen_every, args.scenario_screen_batch), (every, 48))
                self.assertEqual((args.wm_switch_update, args.wm_late_batches), (3000, 6))
