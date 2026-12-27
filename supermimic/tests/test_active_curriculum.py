import unittest
from types import SimpleNamespace as NS

import torch

from supermimic.core.active_curriculum import ScenarioBank, ScenarioResets
from supermimic.core.p4 import sample_starts
from supermimic.core.replay import SequenceReplay
from supermimic.core.scenario import ScenarioReview
from supermimic.tests.test_task_model import fixture


def environment(rough=True):
    origins = torch.arange(60.).reshape(10, 2, 3)
    terrain = NS(cfg=NS(terrain_generator=NS(num_rows=10, num_cols=2)),
                 terrain_levels=torch.zeros(4, dtype=torch.long),
                 terrain_types=torch.zeros(4, dtype=torch.long),
                 terrain_origins=origins, env_origins=origins[0, 0].repeat(4, 1))
    ranges = NS(lin_vel_x=(-1., 2.), lin_vel_y=(-1., 1.), ang_vel_z=(-1., 1.))
    term = NS(cfg=NS(ranges=ranges, rel_standing_envs=.1), vel_command_b=torch.ones(4, 3),
              is_heading_env=torch.ones(4, dtype=torch.bool), is_standing_env=torch.zeros(4, dtype=torch.bool))
    return NS(num_envs=4, device='cpu', scene=NS(terrain=terrain if rough else None),
              command_manager=NS(get_term=lambda name: term), max_episode_length=250,
              observation_manager=NS(_group_obs_term_names={'actor': ['ang', 'gravity', 'command']},
                                     _group_obs_term_dim={'actor': [(4, 3)] * 3}),
              cfg=NS(observations={'actor': NS(history_length=4)}))


def replay_data():
    _, _, starts = fixture()
    values = {k: v[:, 0] for k, v in starts.items()}
    values.update(action=torch.zeros(4, 29), next_state=values['state'],
                  terminated=torch.zeros(4, dtype=torch.bool), truncated=torch.zeros(4, dtype=torch.bool),
                  dynamics_valid=torch.ones(4, dtype=torch.bool), episode_id=torch.zeros(4, dtype=torch.long))
    values['task/scene'] = torch.tensor([0, 3, 6, 1])
    return values


class ActiveCurriculumTests(unittest.TestCase):
    def test_reset_preserves_native_progress_and_holdout(self):
        env = environment()
        terrain = env.scene.terrain
        term = env.command_manager.get_term('twist')
        review = ScenarioReview(env, [0, 1, 2], 0)
        review.weights = torch.zeros_like(review.stats[0])
        review.weights[(5 * 7 + 2) * 3] = 1  # high band, column 1, lateral
        review.weights[6 * 3 + 2] = 1  # recovery pool, stand still
        reset = ScenarioResets(env, review, 1.)
        ids = torch.tensor([1, 3, 0])
        delayed = torch.tensor([False, True, False, False])
        reset.prepare(ids, delayed)
        reset.apply_command(ids)
        self.assertEqual(review.terrain_bin().tolist(), [5, 0, 0, 0])
        self.assertEqual(term.is_heading_env.tolist(), [False, False, True, True])
        self.assertTrue(term.is_standing_env[1])
        torch.testing.assert_close(term.vel_command_b[0], torch.tensor([0., .75, 0.]))
        torch.testing.assert_close(term.vel_command_b[3], torch.ones(3))
        torch.testing.assert_close(terrain.env_origins[0], terrain.terrain_origins[terrain.terrain_levels[0], 1])
        reset.share = 0.
        terrain.terrain_levels[0] = 4  # native scheduler advanced the practice tile
        reset.prepare(ids, delayed)
        self.assertEqual(terrain.terrain_levels[0], 0)
        self.assertEqual(terrain.terrain_types[0], 0)
        torch.testing.assert_close(terrain.env_origins[0], terrain.terrain_origins[0, 0])

    def test_wm_only_mixture_and_boundaries(self):
        torch.manual_seed(12)
        review = ScenarioReview(environment(False), [0, 1, 2], 0., .5)
        review.weights = torch.zeros_like(review.stats[0])
        review.weights[3] = 1
        values = replay_data()
        replay = SequenceReplay(5, 4)
        for step in range(7):
            values['terminated'][1] = step == 3
            values['episode_id'][1] = int(step > 3)
            values['dynamics_valid'][1] = step == 3
            replay.add_values(values)
        windows = replay.sample_prefix_batches(3, 100, 3, [0, 1, 2], ['task/scene'], review=review)
        for w in windows:
            self.assertTrue((w['_env_ids'] < 3).all())
            self.assertTrue((w['_env_ids'][50:] == 1).all())
            self.assertEqual(w['_mask'][50:].sum(), 50)
            self.assertTrue((w['_env_ids'][:50] != 1).any())
        torch.manual_seed(21)
        plain = sample_starts(replay, [0, 1, 2], NS(dt=.02), 60, 3)
        torch.manual_seed(21)
        out = sample_starts(replay, [0, 1, 2], NS(dt=.02), 60, 3, review)
        for key in plain:
            torch.testing.assert_close(plain[key], out[key])

    def test_independent_probe_survives_eviction(self):
        env = environment(False)
        review = ScenarioReview(env, [0, 1, 2], .25)
        bank = ScenarioBank(env, review, 64)
        replay = SequenceReplay(1, 4)
        values = replay_data()
        replay.add_values(values)
        bank.refresh(replay, [0, 1, 2], 8)
        self.assertEqual(bank.filled.tolist(), [True, False, False])
        original = bank.data['task/observation_history'].clone()
        values['task/episode_step'].fill_(249)
        values['task/observation_history'].zero_()
        replay.add_values(values)
        bank.refresh(replay, [0, 1, 2], 8)

        class Probe:
            horizon, heads = 8, NS(dt=.02)

            def __call__(self, starts, screen_only):
                assert screen_only and not torch.is_grad_enabled()
                cmd = starts['task/command'][:, 0]
                torch.testing.assert_close(starts['task/observation_history'][:, 0, -1, 6:9], cmd)
                return (cmd[:, 1] < 0).float()

        bank.preview(Probe())
        self.assertEqual(bank.screened, 7)
        self.assertEqual(bank.exam[9], 1.)
        torch.testing.assert_close(bank.data['task/observation_history'], original)
        restored = ScenarioBank(env, review, 64)
        restored.load_state_dict(bank.state_dict())
        torch.testing.assert_close(restored.exam, bank.exam)
        torch.testing.assert_close(restored.data['task/observation_history'], original)
