"""Unit tests for upgraded GenCoord dynamics, Bryson loss, Muon optimizer,
critic value clamping, and legacy checkpoint resume compatibility (CPU-only)."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from supermimic.adapters.mjlab import PhysicsTransition
from supermimic.contracts import PhysicsState
from supermimic.core.checkpoint import AsyncCheckpointer, atomic_save_with_alias
from supermimic.core.fast import FastP4
from supermimic.core.cuda_graph import CapturedUpdate, graph_state
from supermimic.core.imagination import ValueModel, compute_v_max, update_critic
from supermimic.core.logging import progress
from supermimic.core.optimizers import CompositeOptimizer, build_optimizer, set_lr
from supermimic.core.p4 import START_KEYS, TASK_KEYS, sample_starts
from supermimic.core.policy import _CudaGraphEmpiricalNormalization, create_policy, load_policy
from supermimic.core.replay import SequenceReplay
from supermimic.core.reset_sampling import ReturnSampler, frame_to_bin, sample_frames_from_bins
from supermimic.core.rotations import quat_to_mat
from supermimic.core.sim_context import SimContext, extract_action_scale_offset
from supermimic.core.state import (
    bryson_state_loss,
    gencoord_delta,
    gencoord_features,
    gencoord_integrate,
    pack,
    unpack,
)
from supermimic.core.task_model import TaskHeads, TaskImagination, TaskWorldModel, task_rollout_loss
from supermimic.core.world_model import DYNAMICS_KEYS, WorldModel, contact_targets, rollout_loss
from supermimic.tests.test_task_model import fixture


class UpgradeTests(unittest.TestCase):
    def test_gencoord_zero_prediction_is_constant_velocity(self):
        torch.manual_seed(0)
        B, J = 6, 29
        pos = torch.randn(B, 3)
        quat = torch.nn.functional.normalize(torch.randn(B, 4), dim=-1)
        lin_v = torch.randn(B, 3) * 0.5
        ang_v = torch.zeros(B, 3)
        qj = torch.randn(B, J) * 0.3
        vj = torch.randn(B, J) * 1.0
        state = torch.cat([pos, quat, lin_v, ang_v, qj, vj], dim=-1)

        wm = WorldModel(
            joints=J,
            context_dim=4,
            hidden=(32, 32),
            statistics_mode='running',
            dynamics_mode='gencoord',
            wm_loss_mode='bryson',
            dt=0.02,
            substep_coeff=0.625,
        )
        next_state, contacts = wm(state, torch.zeros(B, J), torch.zeros(B, 4))
        ns = unpack(next_state)
        torch.testing.assert_close(ns.root_pos, pos + lin_v * 0.02, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ns.root_lin_vel_w, lin_v, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ns.joint_pos, qj + vj * 0.02, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(ns.joint_vel, vj, atol=1e-6, rtol=1e-6)
        self.assertEqual(contacts.shape, (B, 3))

    def test_gencoord_singularity_free_at_pitch_90_degrees(self):
        # Pitch = +90 deg and -90 deg: body x-axis points straight up/down (fx=fy=0),
        # where yaw_mat has a singularity. GenCoord must remain smooth with finite gradients.
        J = 12
        half = math.pi / 4.0
        q_pos90 = torch.tensor([[math.cos(half), 0.0, math.sin(half), 0.0]])
        q_neg90 = torch.tensor([[math.cos(half), 0.0, -math.sin(half), 0.0]])
        q_upside = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        quats = torch.cat([q_pos90, q_neg90, q_upside], dim=0)
        state = torch.cat(
            [
                torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, 0.2], [0.0, 0.0, 0.25]]),
                quats,
                torch.randn(3, 3) * 0.2,
                torch.randn(3, 3) * 0.5,
                torch.randn(3, J) * 0.1,
                torch.randn(3, J) * 0.2,
            ],
            dim=-1,
        ).requires_grad_(True)
        pred = (torch.randn(3, 6 + J) * 0.1).requires_grad_(True)

        feat = gencoord_features(state)
        nxt = gencoord_integrate(state, pred, dt=0.02, substep_coeff=0.625)
        loss = feat.square().sum() + bryson_state_loss(state.detach(), nxt).sum()
        loss.backward()

        self.assertTrue(torch.isfinite(feat).all())
        self.assertTrue(torch.isfinite(nxt).all())
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_bryson_loss_matches_official_formula(self):
        torch.manual_seed(1)
        B, J = 8, 29
        gt = torch.cat(
            [
                torch.randn(B, 3),
                torch.nn.functional.normalize(torch.randn(B, 4), dim=-1),
                torch.randn(B, 3),
                torch.randn(B, 3),
                torch.randn(B, J),
                torch.randn(B, J),
            ],
            dim=-1,
        )
        pr = torch.cat(
            [
                gt[:, :3] + torch.randn(B, 3) * 0.01,
                torch.nn.functional.normalize(gt[:, 3:7] + torch.randn(B, 4) * 0.02, dim=-1),
                gt[:, 7:13] + torch.randn(B, 6) * 0.1,
                gt[:, 13 : 13 + J] + torch.randn(B, J) * 0.05,
                gt[:, 13 + J :] + torch.randn(B, J) * 0.5,
            ],
            dim=-1,
        )
        # Reference calculation following official WorldModelLearner._compute_losses
        blocks_gt = {
            'root_pos': gt[:, :3],
            'root_ori': quat_to_mat(gt[:, 3:7]).flatten(-2, -1) * math.sqrt(0.5),
            'joint_pos': gt[:, 13 : 13 + J],
            'joint_vel': gt[:, 13 + J :],
        }
        blocks_pr = {
            'root_pos': pr[:, :3],
            'root_ori': quat_to_mat(pr[:, 3:7]).flatten(-2, -1) * math.sqrt(0.5),
            'joint_pos': pr[:, 13 : 13 + J],
            'joint_vel': pr[:, 13 + J :],
        }
        nominals = {'root_pos': 0.01, 'root_ori': 0.02, 'joint_pos': 0.1, 'joint_vel': 3.14}
        num = sum(
            ((blocks_pr[k] - blocks_gt[k]) ** 2).mean() * (1.0 / nominals[k] ** 2) * blocks_gt[k].shape[-1]
            for k in blocks_gt
        )
        den = sum(blocks_gt[k].shape[-1] for k in blocks_gt)
        expected = num / den
        actual = bryson_state_loss(gt, pr).mean()
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_world_model_gencoord_rollout_and_fullgraph_compile(self):
        torch.manual_seed(2)
        B, T, J, C = 4, 4, 29, 8
        state = torch.zeros(B, T, 13 + 2 * J)
        state[..., 2] = 0.8
        state[..., 3] = 1.0
        window = {
            'state': state,
            'next_state': state.clone(),
            'action': torch.randn(B, T, J) * 0.1,
            'context': torch.randn(B, T, C) * 0.1,
            'labels/feet_in_contact': torch.zeros(B, T, 2),
            'labels/self_collision_raw': torch.zeros(B, T),
            '_mask': torch.ones(B, T, dtype=torch.bool),
        }
        wm = WorldModel(
            joints=J,
            context_dim=C,
            hidden=(32, 32, 32),
            statistics_mode='running',
            dynamics_mode='gencoord',
            wm_loss_mode='bryson',
            dt=0.02,
            substep_coeff=0.625,
        )
        wm.update_stats(state[:, 0], state[:, 0], window['action'][:, 0], window['context'][:, 0])
        compiled_loss = torch.compile(lambda w: rollout_loss(wm, w), fullgraph=True)
        loss, phys, cont = compiled_loss(window)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(phys))
        self.assertTrue(torch.isfinite(cont))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in wm.parameters() if p.grad is not None), 0.0)

    def test_task_world_model_gencoord_and_bptt(self):
        torch.manual_seed(3)
        _, window, starts = fixture(frame_dim=98)
        context_dim = starts['context'].shape[-1]
        wm = TaskWorldModel(
            29,
            context_dim,
            hidden=(32, 32, 32),
            frame_dim=98,
            statistics_mode='running',
            dynamics_mode='gencoord',
            wm_loss_mode='bryson',
            dt=0.02,
            substep_coeff=0.625,
        )
        wm.update_stats(starts['state'][:, 0], starts['state'][:, 0], torch.zeros(4, 29), starts['context'][:, 0])
        wm.update_task_stats(starts['task/observation_history'][:, 0], torch.zeros(4), torch.ones(4, dtype=torch.bool))
        opt = build_optimizer(wm, lr=2e-4, optimizer_type='muon', hidden_style='trunk_hidden')
        loss, _, _ = task_rollout_loss(wm, window)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Roundtrip architecture & checkpoint
        wm2 = TaskWorldModel(**wm.architecture())
        wm2.load_state_dict(wm.state_dict())
        self.assertEqual(wm2.dynamics_mode, 'gencoord')
        self.assertEqual(wm2.wm_loss_mode, 'bryson')

    def test_muon_optimizer_partition_lr_and_checkpoint(self):
        wm = WorldModel(
            joints=29,
            context_dim=6,
            hidden=(32, 32, 32),
            statistics_mode='running',
            dynamics_mode='gencoord',
            wm_loss_mode='bryson',
        )
        opt_wm = build_optimizer(wm, lr=2e-4, optimizer_type='muon', hidden_style='trunk_hidden')
        self.assertIsInstance(opt_wm, CompositeOptimizer)
        self.assertEqual(len(opt_wm.optimizers), 2)
        self.assertIsInstance(opt_wm.optimizers[0], torch.optim.Adam)
        self.assertIsInstance(opt_wm.optimizers[1], torch.optim.Muon)
        # trunk has 3 linears: trunk[0] (input -> Adam), trunk[3] and trunk[6] (hidden -> Muon)
        muon_params = opt_wm.optimizers[1].param_groups[0]['params']
        self.assertEqual(len(muon_params), 2)
        self.assertTrue(all(p.shape == (32, 32) for p in muon_params))

        policy, _ = create_policy('cpu', 384, 864, 29)
        opt_actor = build_optimizer(
            policy.actor, lr=2e-4, optimizer_type='muon', betas=(0.9, 0.95), hidden_style='sequential_inner'
        )
        # Actor MLPs: 384->512 (Adam), 512->256 (Muon), 256->128 (Muon), 128->29 (Adam)
        self.assertEqual(len(opt_actor.optimizers[1].param_groups[0]['params']), 2)

        critic = ValueModel(wm.input_mean.numel(), normalize=True)
        opt_v = build_optimizer(critic, lr=2e-4, optimizer_type='muon', hidden_style='sequential_inner')
        # Critic MLPs: inp->256 (Adam), 256->128 (Muon), 128->1 (Adam)
        self.assertEqual(len(opt_v.optimizers[1].param_groups[0]['params']), 1)

        # LR update propagates to both Adam and Muon
        for g in opt_actor.param_groups:
            g['lr'] = 1e-4
        self.assertEqual(opt_actor.optimizers[0].param_groups[0]['lr'], 1e-4)
        self.assertEqual(opt_actor.optimizers[1].param_groups[0]['lr'], 1e-4)

        # Step and state_dict roundtrip
        x = torch.randn(4, 384)
        policy.actor(x).square().mean().backward()
        opt_actor.step()
        sd = opt_actor.state_dict()
        opt_actor2 = build_optimizer(
            policy.actor, lr=2e-4, optimizer_type='muon', betas=(0.9, 0.95), hidden_style='sequential_inner'
        )
        opt_actor2.load_state_dict(sd)

        # Legacy Adam returns plain torch.optim.Adam
        opt_legacy = build_optimizer(wm, lr=2e-4, optimizer_type='adam', hidden_style='trunk_hidden')
        self.assertIsInstance(opt_legacy, torch.optim.Adam)

    def test_critic_value_clamping_upper_only(self):
        # Upper clamp caps explosive positive targets while preserving negative termination returns
        critic = ValueModel(10, normalize=False)
        with torch.no_grad():
            critic.net[-1].bias.fill_(50.0)
        opt = build_optimizer(critic, lr=1e-3, optimizer_type='muon', hidden_style='sequential_inner')
        rollout = {
            'critic_inputs': torch.randn(5, 8, 10),
            'rewards': torch.tensor([[1.0, -4.0] * 4] * 4, dtype=torch.float32),
            'continuations': torch.tensor([[1.0, 0.0] * 4] * 4, dtype=torch.float32),
        }
        _, diag = update_critic(
            critic, opt, rollout, epochs=1, minibatches=2, return_tensor=True, return_metrics=True, v_max=7.75
        )
        # Positive targets clamped at 7.75; negative terminal rewards (-4.0) untouched
        self.assertLessEqual(float(diag['critic_target_abs_max']), 7.75 + 1e-5)

        # Verify compute_v_max
        terms = {
            'a': SimpleNamespace(weight=1.0),
            'b': SimpleNamespace(weight=2.5),
            'pen': SimpleNamespace(weight=-200.0),
        }
        fake_env = SimpleNamespace(
            step_dt=0.02,
            cfg=SimpleNamespace(scale_rewards_by_dt=True),
            reward_manager=SimpleNamespace(
                active_terms=list(terms),
                get_term_cfg=lambda n: terms[n],
            ),
        )
        fake_amp = SimpleNamespace(discriminator=SimpleNamespace(task_reward_lerp=0.75, amp_reward_coef=0.1))
        self.assertAlmostEqual(compute_v_max(fake_env, 0.99, None, -1.0), 7.0, places=5)
        self.assertAlmostEqual(compute_v_max(fake_env, 0.99, fake_amp, -1.0), 7.75, places=5)
        self.assertAlmostEqual(compute_v_max(fake_env, 0.99, fake_amp, 12.0), 12.0, places=5)
        self.assertIsNone(compute_v_max(fake_env, 0.99, fake_amp, 0.0))

    def test_compact_sim_context_and_action_scaling(self):
        # Build minimal fake env mirroring T800 DR events and action manager
        E, J = 4, 25
        robot = SimpleNamespace(
            geom_names=['body_col', 'left_foot1_collision', 'right_foot1_collision'],
            body_names=['LINK_BASE', 'LINK_WAIST_YAW'],
            joint_names=[f'j{i}' for i in range(J)],
            indexing=SimpleNamespace(
                geom_ids=torch.tensor([10, 11, 12]),
                body_ids=torch.tensor([1, 2]),
            ),
            data=SimpleNamespace(encoder_bias=torch.full((E, J), 0.015)),
        )
        geom_friction = torch.zeros(E, 20, 3)
        geom_friction[:, 11, 0] = 1.2  # upper bound of (0.3, 1.2) -> normalized +1.0
        body_ipos = torch.zeros(E, 5, 3)
        nominal_ipos = torch.tensor([0.0, 0.0, 0.15])
        # Add upper bound (+0.025, -0.025, +0.03) on top of nominal -> (+1, -1, +1)
        body_ipos[:, 2, :] = nominal_ipos + torch.tensor([0.025, -0.025, 0.03])
        mj_model = SimpleNamespace(body_ipos=torch.zeros(5, 3))
        mj_model.body_ipos[2] = nominal_ipos

        fake_env = SimpleNamespace(
            num_envs=E,
            device='cpu',
            scene={'robot': robot},
            sim=SimpleNamespace(
                model=SimpleNamespace(geom_friction=geom_friction, body_ipos=body_ipos),
                mj_model=mj_model,
            ),
            cfg=SimpleNamespace(
                events={
                    'foot_friction': SimpleNamespace(
                        params={
                            'ranges': (0.3, 1.2),
                            'asset_cfg': SimpleNamespace(name='robot', geom_names=('left_foot1_collision', 'right_foot1_collision')),
                        }
                    ),
                    'base_com': SimpleNamespace(
                        params={
                            'operation': 'add',
                            'ranges': {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.03, 0.03)},
                            'asset_cfg': SimpleNamespace(name='robot', body_names=('LINK_WAIST_YAW',)),
                        }
                    ),
                    'encoder_bias': SimpleNamespace(
                        params={
                            'bias_range': (-0.015, 0.015),
                            'asset_cfg': SimpleNamespace(name='robot'),
                        }
                    ),
                }
            ),
            action_manager=SimpleNamespace(
                active_terms=['joint_pos'],
                total_action_dim=J,
                get_term=lambda _: SimpleNamespace(
                    _scale=torch.full((E, J), 0.5),
                    _offset=torch.linspace(-0.2, 0.2, J).unsqueeze(0).expand(E, J).clone(),
                ),
            ),
        )

        ctx = SimContext.from_env(fake_env)
        self.assertEqual(ctx.output_dim, 1 + 3 + J)
        self.assertEqual(ctx.schema, {'foot_friction': 1, 'base_com': 3, 'encoder_bias': J})
        vec = ctx.read(fake_env)
        self.assertEqual(vec.shape, (E, 1 + 3 + J))
        torch.testing.assert_close(vec[:, 0], torch.ones(E), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vec[:, 1:4], torch.tensor([[1.0, -1.0, 1.0]]).expand(E, 3), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vec[:, 4:], torch.ones(E, J), atol=1e-5, rtol=1e-5)

        scale, offset = extract_action_scale_offset(fake_env)
        wm = WorldModel(
            joints=J,
            context_dim=ctx.output_dim,
            hidden=(16, 16),
            statistics_mode='running',
            dynamics_mode='gencoord',
            wm_loss_mode='bryson',
            scale_actions=True,
            action_scale=scale,
            action_offset=offset,
        )
        raw_act = torch.randn(E, J)
        torch.testing.assert_close(wm.proc_action(raw_act), raw_act * scale + offset)
        # Roundtrip via architecture + state_dict preserves buffers
        wm2 = WorldModel(**wm.architecture())
        wm2.load_state_dict(wm.state_dict())
        torch.testing.assert_close(wm2.action_scale, scale)
        torch.testing.assert_close(wm2.action_offset, offset)

    def test_cuda_graph_helpers_and_inplace_norm_on_cpu(self):
        norm = _CudaGraphEmpiricalNormalization([8], until=1e8)
        ptr_before = norm._std.data_ptr()
        norm.update(torch.randn(16, 8) * 3.0 + 1.0)
        self.assertEqual(norm._std.data_ptr(), ptr_before)

        lin = nn.Linear(4, 4)
        opt = build_optimizer(lin, lr=2e-4, optimizer_type='adam')
        set_lr(opt, 1e-4)
        self.assertAlmostEqual(opt.param_groups[0]['lr'], 1e-4)
        cap = CapturedUpdate(lambda x: lin(x).sum(), lambda: graph_state([lin], [opt]))
        out = cap(torch.randn(2, 4))
        self.assertTrue(torch.isfinite(out))

    def test_cli_new_defaults_and_legacy_resume_compatibility(self):
        import src.tasks  # noqa: F401
        from scripts.train import TrainConfig
        from supermimic.cli import build_arguments
        from supermimic.train_fast import arguments

        # 1. Fresh run defaults to upgraded stack (gencoord + bryson + muon + compact + scale_actions + bf16 + batch 2048)
        cfg = TrainConfig.from_task('EngineAI-T800-AMP-Flat')
        parsed, _ = arguments(build_arguments('EngineAI-T800-AMP-Flat', cfg, Path('/tmp/unused'), 'cuda:0'))
        self.assertEqual(parsed.dynamics_mode, 'gencoord')
        self.assertEqual(parsed.wm_loss_mode, 'bryson')
        self.assertEqual(parsed.optimizer, 'muon')
        self.assertEqual(parsed.context_mode, 'compact')
        self.assertTrue(parsed.scale_actions)
        self.assertEqual(parsed.precision, 'bf16')
        self.assertEqual(parsed.batch_size, 4096)
        self.assertEqual(parsed.actor_microbatch, 4096)
        self.assertEqual(parsed.critic_value_clamp, -1.0)
        self.assertTrue(parsed.critic_layer_norm)
        self.assertTrue(parsed.actor_layer_norm)
        self.assertEqual(parsed.actor_hidden_dims, '512,256,128')
        self.assertTrue(parsed.encoder_bias_obs)
        self.assertEqual(parsed.reset_sampling, 'return')
        self.assertEqual(parsed.holdout_fraction, 0.0)
        self.assertAlmostEqual(parsed.exploration_final, 0.01)
        self.assertEqual(parsed.exploration_decay_updates, 10000)
        self.assertEqual(parsed.compile_mode, 'default')
        self.assertFalse(parsed.activation_checkpointing)
        self.assertTrue(parsed.async_checkpoint)
        self.assertTrue(parsed.slim_replay)
        self.assertFalse(parsed.cuda_graphs)
        self.assertTrue(cfg.env.observations['actor'].terms['joint_pos'].params.get('biased'))

        # 2. Resuming a legacy checkpoint (without new keys) resolves to legacy defaults cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / 'last.pt'
            legacy_wm = WorldModel(29, 10, hidden=(16, 16), statistics_mode='running')
            self.assertNotIn('action_scale', legacy_wm.state_dict())
            legacy_ckpt = {
                'fast_schema': 3,
                'initialization': 'scratch',
                'update': 1000,
                'architecture': legacy_wm.architecture(),
                'world_model': legacy_wm.state_dict(),
                'config': {
                    'task_id': 'EngineAI-T800-AMP-Flat',
                    'num_envs': 4090,
                    'batch_size': 1024,
                    'wm_batch_size': 2048,
                    'buffer_steps': 256,
                    'warmup_steps': 64,
                    'horizon': 32,
                    'utd': 0.4,
                    'wm_batches': 10,
                    'critic_epochs': 5,
                    'critic_minibatches': 4,
                    'wm_pretrain_updates': 500,
                    'wm_width': 2048,
                    'exploration_initial': 0.1,
                    'exploration_final': 0.1,
                    'exploration_decay_updates': 5000,
                    'lr_decay_updates': 250000,
                    'gamma': 0.99,
                    'gae_lambda': 0.95,
                    'actor_lr': 2e-4,
                    'discriminator_lr': 1e-5,
                    'precision': 'fp32',
                    'seed': 42,
                    'compile': True,
                },
            }
            torch.save(legacy_ckpt, ckpt_path)

            args = [
                '--task', 'EngineAI-T800-AMP-Flat',
                '--output', '/tmp/unused',
                '--updates', '2000',
                '--resume', str(ckpt_path),
            ]
            parsed_legacy, loaded = arguments(args)
            self.assertEqual(parsed_legacy.dynamics_mode, 'local_increment')
            self.assertEqual(parsed_legacy.wm_loss_mode, 'delta_std')
            self.assertEqual(parsed_legacy.optimizer, 'adam')
            self.assertEqual(parsed_legacy.context_mode, 'full')
            self.assertFalse(parsed_legacy.scale_actions)
            self.assertEqual(parsed_legacy.precision, 'fp32')
            self.assertEqual(parsed_legacy.batch_size, 1024)
            self.assertEqual(parsed_legacy.critic_value_clamp, 0.0)
            self.assertFalse(parsed_legacy.critic_layer_norm)
            self.assertFalse(parsed_legacy.actor_layer_norm)
            self.assertFalse(parsed_legacy.encoder_bias_obs)
            self.assertEqual(parsed_legacy.reset_sampling, 'uniform')
            self.assertFalse(parsed_legacy.cuda_graphs)
            restored_wm = WorldModel(**loaded['architecture'])
            restored_wm.load_state_dict(loaded['world_model'])
            self.assertEqual(restored_wm.dynamics_mode, 'local_increment')
            self.assertFalse(restored_wm.scale_actions)

            # Resuming legacy checkpoint with explicit overrides (critic clamp / bf16 / batch_size / zero exploration) is permitted
            parsed_override, _ = arguments(args + [
                '--critic-value-clamp', '-1.0', '--precision', 'bf16', '--batch-size', '2048',
                '--exploration-initial', '0.0', '--exploration-final', '0.0', '--reset-sampling', 'return',
            ])
            self.assertEqual(parsed_override.critic_value_clamp, -1.0)
            self.assertEqual(parsed_override.precision, 'bf16')
            self.assertEqual(parsed_override.batch_size, 2048)
            self.assertEqual(parsed_override.exploration_initial, 0.0)
            self.assertEqual(parsed_override.exploration_final, 0.0)
            self.assertEqual(parsed_override.reset_sampling, 'return')

    def test_slim_replay_causal_history_and_zero_sync_sampling(self):
        torch.manual_seed(11)
        E, H, D, J, C = 4, 4, 16, 12, 8
        allowed = set(DYNAMICS_KEYS) | set(START_KEYS)
        full_rb = SequenceReplay(16, E, 'cpu', allowed_keys=None, causal_obs_history=False)
        slim_rb = SequenceReplay(16, E, 'cpu', allowed_keys=allowed, causal_obs_history=True)

        episode_ids = torch.zeros(E, dtype=torch.long)
        # Simulate CircularBuffer reset-padded 4-frame actor histories per env
        cur_hist = torch.randn(E, 1, D).expand(E, H, D).clone()
        just_reset = torch.zeros(E, dtype=torch.bool)
        for t in range(10):
            # Step t frame (for envs that did not just reset at t-1, shift in a new observation)
            if t > 0:
                new_f = torch.randn(E, D)
                shifted = torch.cat([cur_hist[:, 1:], new_f[:, None]], dim=1)
                cur_hist = torch.where(just_reset.view(E, 1, 1), cur_hist, shifted)
            term = torch.zeros(E, dtype=torch.bool)
            trunc = torch.zeros(E, dtype=torch.bool)
            if t == 3:
                term[1] = True
            if t == 6:
                trunc[2] = True
            ps = PhysicsState(
                torch.randn(E, 3),
                torch.nn.functional.normalize(torch.randn(E, 4), dim=-1),
                torch.randn(E, 3),
                torch.randn(E, 3),
                torch.randn(E, J),
                torch.randn(E, J),
            )
            nps = PhysicsState(
                ps.root_pos + 0.01,
                ps.root_quat_wxyz,
                ps.root_lin_vel_w,
                ps.root_ang_vel_w,
                ps.joint_pos,
                ps.joint_vel,
            )
            task = {
                'observation_history': cur_hist.clone(),
                'command': torch.zeros(E, 3),
                'heading_target': torch.zeros(E),
                'command_time_left': torch.full((E,), 4.0),
                'is_heading_env': torch.zeros(E, dtype=torch.bool),
                'is_standing_env': torch.zeros(E, dtype=torch.bool),
                'recovery_enabled': torch.tensor([True, False, True, False]),
                'recovery_counter': torch.zeros(E, dtype=torch.long),
                'episode_step': torch.full((E,), t, dtype=torch.long),
                'previous_action': torch.zeros(E, J),
            }
            next_task = {k: v.clone() for k, v in task.items()}
            labels = {
                'feet_in_contact': torch.zeros(E, 2, dtype=torch.bool),
                'self_collision_raw': torch.zeros(E),
                'feet_velocity_xy': torch.randn(E, 2, 2),
                'feet_ground_contact/force_history': torch.randn(E, 4, 3),
            }
            tr = PhysicsTransition(
                ps, nps, torch.randn(E, J), torch.randn(E, C),
                task, next_task, term, trunc, torch.randn(E), episode_ids.clone(), labels,
            )
            full_rb.add(tr)
            slim_rb.add(tr)
            # Simulate reset padding in env obs buffer on next step
            done = term | trunc
            just_reset = done
            episode_ids += done.long()
            if done.any():
                reset_f = torch.randn(E, D)
                cur_hist = torch.where(done.view(E, 1, 1), reset_f[:, None].expand(E, H, D), cur_hist)

        # Verify unused bloat keys dropped & history stored as 1-frame
        self.assertNotIn('reward', slim_rb.storage)
        self.assertNotIn('labels/feet_velocity_xy', slim_rb.storage)
        self.assertNotIn('labels/feet_ground_contact/force_history', slim_rb.storage)
        self.assertNotIn('next_task/observation_history', slim_rb.storage)
        self.assertIn('task/obs_frame', slim_rb.storage)
        self.assertEqual(slim_rb.storage['task/obs_frame'].shape, (16, E, D))

        # Exact match between reconstructed 4-frame causal history and full 4-frame history across ALL (age, env)
        ages = torch.arange(10).repeat_interleave(E)
        envs = torch.arange(E).repeat(10)
        g_full = full_rb.gather(ages, envs, 1, ['task/observation_history'])['task/observation_history']
        g_slim = slim_rb.gather(ages, envs, 1, ['task/observation_history'])['task/observation_history']
        torch.testing.assert_close(g_slim, g_full)

        # Verify sample, sample_prefix_batches, and sample_starts
        s_one = slim_rb.sample(16, 4, [0, 1, 2], DYNAMICS_KEYS)
        self.assertEqual(s_one['state'].shape, (16, 4, 13 + 2 * J))
        batches = slim_rb.sample_prefix_batches(3, 8, 4, [0, 1, 2], DYNAMICS_KEYS)
        self.assertEqual(len(batches), 3)
        self.assertEqual(batches[0]['state'].shape, (8, 4, 13 + 2 * J))
        self.assertEqual(batches[0]['_mask'].shape, (8, 4))

        starts = sample_starts(slim_rb, [0, 1, 2], SimpleNamespace(dt=0.02), batch=10, horizon=8)
        self.assertEqual(starts['task/observation_history'].shape, (10, 1, H, D))

    def test_vectorized_wm_losses_match_step_by_step(self):
        torch.manual_seed(12)
        B, T, J, C = 5, 4, 12, 6
        for dyn_mode, loss_mode in [('local_increment', 'delta_std'), ('gencoord', 'bryson')]:
            wm = WorldModel(
                joints=J,
                context_dim=C,
                hidden=(16, 16),
                statistics_mode='running',
                dynamics_mode=dyn_mode,
                wm_loss_mode=loss_mode,
            )
            state = torch.zeros(B, T, 13 + 2 * J)
            state[..., 2] = 0.8
            state[..., 3] = 1.0
            window = {
                'state': state,
                'next_state': state + 0.01 * torch.randn_like(state),
                'action': torch.randn(B, T, J) * 0.1,
                'context': torch.randn(B, T, C) * 0.1,
                'labels/feet_in_contact': torch.randint(0, 2, (B, T, 2)).float(),
                'labels/self_collision_raw': torch.randint(0, 2, (B, T)).float(),
                '_mask': torch.tensor([
                    [True, True, True, True],
                    [True, True, False, False],
                    [True, False, False, False],
                    [True, True, True, False],
                    [True, True, True, True],
                ]),
            }
            wm.update_stats(state[:, 0], window['next_state'][:, 0], window['action'][:, 0], window['context'][:, 0])
            tot, phys, cont = rollout_loss(wm, window)

            # Explicit step-by-step reference
            s = window['state'][:, 0]
            targs = contact_targets(window)
            m = window['_mask']
            sl, cl = [], []
            for t in range(T):
                s = torch.where(m[:, t, None], s, window['state'][:, 0])
                s, logits = wm(s, window['action'][:, t], window['context'][:, t])
                w = m[:, t].float()
                sl.append((wm.state_loss(window['next_state'][:, t], s) * w).mean())
                cl.append((nn.functional.binary_cross_entropy_with_logits(logits, targs[:, t], reduction='none').mean(-1) * w).mean())
            ref_p = torch.stack(sl).mean()
            ref_c = torch.stack(cl).mean()
            torch.testing.assert_close(phys, ref_p, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(cont, ref_c, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(tot, ref_p + 0.1 * ref_c, atol=1e-6, rtol=1e-6)

        # Also check TaskWorldModel vectorized loss vs step-by-step
        wm_t, win_t, _ = fixture(frame_dim=98)
        win_t['terminated'][:, 0] = True
        tot_t, phys_t, aux_t = task_rollout_loss(wm_t, win_t)
        self.assertTrue(torch.isfinite(tot_t) and torch.isfinite(phys_t) and torch.isfinite(aux_t))

    def test_chunked_imagination_and_activation_checkpointing(self):
        torch.manual_seed(13)
        # TaskImagination chunked vs activation checkpointing equivalence
        wm, _, starts = fixture(frame_dim=98)
        starts = {k: v.repeat(2, 1, *([1] * (v.ndim - 2))) if v.ndim > 2 else v.repeat(2, 1) for k, v in starts.items()}
        actor_a = nn.Sequential(nn.Linear(4 * 98, 29), nn.Tanh())
        actor_b = nn.Sequential(nn.Linear(4 * 98, 29), nn.Tanh())
        actor_b.load_state_dict(actor_a.state_dict())
        critic = ValueModel(wm.input_mean.numel(), normalize=True, layer_norm=True)
        heads = SimpleNamespace(max_episode_steps=250, dt=0.02, heading_stiffness=0.5, yaw_range=(-1, 1))
        heads.command = lambda state, task: TaskHeads.command(heads, state, task)

        eng_plain = TaskImagination(
            wm, actor_a, nn.Identity(), critic, heads,
            precision='fp32', horizon=16, chunk_size=8, activation_checkpointing=False,
        )
        eng_plain.action_start = 69
        eng_ckpt = TaskImagination(
            wm, actor_b, nn.Identity(), critic, heads,
            precision='fp32', horizon=16, chunk_size=8, activation_checkpointing=True,
        )
        eng_ckpt.action_start = 69

        with torch.no_grad():
            res_p = eng_plain(starts)
        # Run with grads for both
        for p in [*wm.parameters(), *critic.parameters()]:
            p.requires_grad_(False)
        out_p = eng_plain(starts)
        (-out_p['objective']).backward()
        out_c = eng_ckpt(starts)
        (-out_c['objective']).backward()

        torch.testing.assert_close(out_p['objective'], out_c['objective'], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out_p['critic_inputs'], out_c['critic_inputs'], atol=1e-6, rtol=1e-6)
        for pa, pb in zip(actor_a.parameters(), actor_b.parameters(), strict=True):
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-5, rtol=1e-5)

        # FastP4 chunked vs activation checkpointing equivalence (zero noise so deterministic)
        J = 12
        wm_f = WorldModel(J, 4, hidden=(16, 16), statistics_mode='running', dynamics_mode='gencoord', wm_loss_mode='bryson')
        obs_dim = 3 + 3 + 3 + J + J + J
        hist_len = 4
        act1 = nn.Sequential(nn.Linear(hist_len * obs_dim, J), nn.Tanh())
        act2 = nn.Sequential(nn.Linear(hist_len * obs_dim, J), nn.Tanh())
        act2.load_state_dict(act1.state_dict())
        from rsl_rl.utils.utils import Normalizer
        from supermimic.core.normalization import TensorAMPNormalizer
        crit_f = ValueModel(wm_f.input_mean.numel() + 11, normalize=False, layer_norm=True)
        amp_f = SimpleNamespace(
            normalizer=TensorAMPNormalizer(Normalizer(30), 'cpu'),
            device='cpu',
            reward=lambda s, ns, tr: (tr, torch.zeros_like(tr)),
        )
        feat_f = SimpleNamespace(bodies=[0, 1], anchor=0)
        heads_f = SimpleNamespace(
            dt=0.02, maximum=250, max_episode_steps=250,
            command=lambda s, t: torch.zeros(s.shape[0], 3),
            advance=lambda s, t: (
                {**t, 'episode_step': t['episode_step'] + 1, 'command_time_left': t['command_time_left'] - 0.02},
                torch.zeros(s.shape[0], dtype=torch.bool),
                torch.zeros(s.shape[0], dtype=torch.bool),
                torch.zeros(s.shape[0], dtype=torch.bool),
                torch.ones(s.shape[0]),
            ),
            noisy_observation=lambda s, a, c, rand_u=None: torch.cat([s[:, :9], a, s[:, 13 : 13 + J], s[:, 13 : 13 + J]], dim=-1),
            kin=lambda s: (
                s.root_pos[:, None].expand(-1, 2, -1),
                s.root_quat_wxyz[:, None].expand(-1, 2, -1),
                s.root_lin_vel_w[:, None].expand(-1, 2, -1),
                s.root_ang_vel_w[:, None].expand(-1, 2, -1),
            ),
            reward_terms=lambda s, ns, a, p, cmd, dly, dth, cnt, kinematics=None: {'trk': torch.ones(s.shape[0])},
        )
        starts_f = {
            'state': torch.cat([
                torch.zeros(4, 1, 2), torch.full((4, 1, 1), 0.8),
                torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(4, 1, 4),
                torch.zeros(4, 1, 6 + 2 * J),
            ], dim=-1),
            'context': torch.zeros(4, 1, 4),
            'task/observation_history': torch.zeros(4, 1, hist_len, obs_dim),
            'task/previous_action': torch.zeros(4, 1, J),
            'task/command': torch.zeros(4, 1, 3),
            'task/heading_target': torch.zeros(4, 1),
            'task/command_time_left': torch.full((4, 1), 5.0),
            'task/is_heading_env': torch.zeros(4, 1, dtype=torch.bool),
            'task/is_standing_env': torch.zeros(4, 1, dtype=torch.bool),
            'task/recovery_enabled': torch.zeros(4, 1, dtype=torch.bool),
            'task/recovery_counter': torch.zeros(4, 1, dtype=torch.long),
            'task/episode_step': torch.zeros(4, 1, dtype=torch.long),
        }
        for p in [*wm_f.parameters(), *crit_f.parameters()]:
            p.requires_grad_(False)
        fp1 = FastP4(wm_f, act1, nn.Identity(), crit_f, heads_f, amp_f, feat_f, compile=False, horizon=16, chunk_size=8, activation_checkpointing=False)
        fp2 = FastP4(wm_f, act2, nn.Identity(), crit_f, heads_f, amp_f, feat_f, compile=False, horizon=16, chunk_size=8, activation_checkpointing=True)
        o1 = fp1(starts_f); (-o1['objective']).backward()
        o2 = fp2(starts_f); (-o2['objective']).backward()
        torch.testing.assert_close(o1['objective'], o2['objective'], atol=1e-6, rtol=1e-6)
        for pa, pb in zip(act1.parameters(), act2.parameters(), strict=True):
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-5, rtol=1e-5)

    def test_value_model_layer_norm_and_compiled_critic_update(self):
        torch.manual_seed(14)
        critic = ValueModel(12, normalize=True, layer_norm=True)
        self.assertTrue(any(isinstance(m, nn.LayerNorm) for m in critic.net))
        opt = build_optimizer(critic, lr=1e-3, optimizer_type='muon', hidden_style='sequential_inner')
        rollout = {
            'critic_inputs': torch.randn(9, 8, 12),
            'rewards': torch.randn(8, 8) * 0.1,
            'continuations': torch.ones(8, 8),
        }
        vloss, diag = update_critic(
            critic, opt, rollout, epochs=2, minibatches=4,
            return_tensor=True, return_metrics=True, v_max=10.0, compile_step=True,
        )
        self.assertTrue(torch.isfinite(vloss))
        self.assertIn('critic_target_abs_max', diag)

    def test_async_checkpointer_hardlink_and_profile_logging(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            t = torch.tensor([1.0, 2.0, 3.0])
            payload = {'update': 10, 'w': t}
            ckpt = AsyncCheckpointer(enabled=True)
            primary = tmp / 'model_10.pt'
            alias = tmp / 'last.pt'
            ckpt.save(payload, primary, alias)
            # Mutate original tensor immediately after save() returns; snapshot_to_cpu must isolate saved data
            t.fill_(999.0)
            ckpt.close()
            self.assertTrue(primary.exists() and alias.exists())
            self.assertEqual(primary.stat().st_ino, alias.stat().st_ino)
            loaded = torch.load(alias, map_location='cpu', weights_only=False)
            torch.testing.assert_close(loaded['w'], torch.tensor([1.0, 2.0, 3.0]))

            # Standalone atomic_save_with_alias
            p2, a2 = tmp / 'model_20.pt', tmp / 'actor_final.pt'
            atomic_save_with_alias({'x': 42}, p2, a2)
            self.assertEqual(p2.stat().st_ino, a2.stat().st_ino)

        # Render profile metrics line without errors
        sample_metrics = {
            'update': 50, 'elapsed_seconds': 10.0, 'eta_seconds': 90.0,
            'first_interval_includes_compile': False, 'updates_per_second': 5.0,
            'transitions_per_second': 50000.0, 'transitions': 500000,
            'critic_loss': 0.01, 'critic_loss_peak': 0.02, 'wm_loss': 0.05,
            'discriminator_loss': 0.3, 'imagined_return': 2.0,
            'actor_gradient_norm': 1.5, 'actor_gradient_norm_peak': 3.0,
            'recovery_mode_fraction': 0.25,
            'time_collect_ms': 30.0, 'time_sample_ms': 2.0, 'time_wm_ms': 40.0,
            'time_amp_ms': 5.0, 'time_policy_ms': 18.0, 'time_critic_ms': 5.0,
        }
        progress(sample_metrics, 1000, terminal_format='pretty')

    def test_actor_layer_norm_auto_load_and_onnx_export(self):
        import numpy as np
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 1. LayerNorm+GELU actor with custom hidden widths
            pol_ln, norm_ln = create_policy(
                'cpu', actor_obs=336, critic_obs=816, actions=25,
                actor_layer_norm=True, actor_hidden_dims=(1024, 512, 256),
            )
            self.assertTrue(any(isinstance(m, nn.LayerNorm) for m in pol_ln.actor))
            self.assertTrue(any(isinstance(m, nn.GELU) for m in pol_ln.actor))
            norm_ln.train(); norm_ln.update(torch.randn(32, 336)); norm_ln.eval()

            opt_act = build_optimizer(
                pol_ln.actor, lr=2e-4, optimizer_type='muon', betas=(0.9, 0.95), hidden_style='sequential_inner'
            )
            # 4 Linear layers -> 2 inner hidden Linear weights assigned to Muon
            self.assertEqual(len(opt_act.optimizers[1].param_groups[0]['params']), 2)

            ckpt_ln = tmp / 'actor_ln.pt'
            torch.save({'model_state_dict': pol_ln.state_dict(), 'obs_norm_state_dict': norm_ln.state_dict()}, ckpt_ln)
            loaded_ln, loaded_norm = load_policy(ckpt_ln, 'cpu')
            obs = torch.randn(4, 336)
            torch.testing.assert_close(pol_ln.act_inference(norm_ln(obs)), loaded_ln.act_inference(loaded_norm(obs)))

            # 2. Verify ONNX export + onnxruntime parity (matches scripts/export_sim2sim.py contract)
            class _ExportWrap(nn.Module):
                def __init__(self, a, n):
                    super().__init__()
                    self.actor = a; self.normalizer = n
                def forward(self, x):
                    return self.actor(self.normalizer(x))

            wrap = _ExportWrap(loaded_ln.actor, loaded_norm).eval()
            onnx_path = tmp / 'policy.onnx'
            torch.onnx.export(
                wrap, torch.zeros(1, 336), str(onnx_path),
                input_names=['observation'], output_names=['action'], opset_version=17, dynamo=False,
            )
            sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
            test_obs = torch.randn(1, 336)
            expected = wrap(test_obs).detach().numpy()
            actual = sess.run(['action'], {'observation': test_obs.numpy()})[0]
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)

    def test_encoder_bias_imagined_observation_injection(self):
        # Verify SimContext.find/denormalize and VelocityHeads closed-loop encoder_bias injection
        E, J = 4, 6
        bias_phys = torch.linspace(-0.015, 0.015, J).unsqueeze(0).expand(E, J).clone()
        robot = SimpleNamespace(
            geom_names=['left_foot1_collision'],
            body_names=['LINK_BASE', 'LINK_WAIST_YAW'],
            joint_names=[f'j{i}' for i in range(J)],
            indexing=SimpleNamespace(
                geom_ids=torch.tensor([0]),
                body_ids=torch.tensor([0, 1]),
                root_body_id=0,
                joint_ids=torch.arange(J),
                joint_q_adr=torch.arange(7, 7 + J),
                joint_v_adr=torch.arange(6, 6 + J),
            ),
            data=SimpleNamespace(
                encoder_bias=bias_phys,
                default_joint_pos=torch.zeros(E, J),
                default_joint_vel=torch.zeros(E, J),
                soft_joint_pos_limits=torch.tensor([[-1.0, 1.0]] * J).unsqueeze(0).expand(E, J, 2),
            ),
        )
        fake_env = SimpleNamespace(
            num_envs=E,
            device='cpu',
            step_dt=0.02,
            scene={'robot': robot},
            sim=SimpleNamespace(
                model=SimpleNamespace(geom_friction=torch.full((E, 1, 3), 0.75)),
                mj_model=SimpleNamespace(
                    nbody=2,
                    body_parentid=torch.tensor([0, 0]).numpy(),
                    body_pos=torch.zeros(2, 3).numpy(),
                    body_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2).numpy(),
                    body_jntnum=torch.tensor([0, 0]).numpy(),
                    body_jntadr=torch.tensor([-1, -1]).numpy(),
                    jnt_type=torch.zeros(1, dtype=torch.int32).numpy(),
                    jnt_axis=torch.zeros(1, 3).numpy(),
                    jnt_qposadr=torch.zeros(1, dtype=torch.int32).numpy(),
                    jnt_dofadr=torch.zeros(1, dtype=torch.int32).numpy(),
                ),
            ),
            cfg=SimpleNamespace(
                observations={'actor': SimpleNamespace(enable_corruption=False)},
                events={
                    'foot_friction': SimpleNamespace(
                        params={'ranges': (0.3, 1.2), 'asset_cfg': SimpleNamespace(name='robot', geom_names=('left_foot1_collision',))}
                    ),
                    'encoder_bias': SimpleNamespace(
                        params={'bias_range': (-0.015, 0.015), 'asset_cfg': SimpleNamespace(name='robot')}
                    ),
                },
            ),
            observation_manager=SimpleNamespace(
                _group_obs_term_names={'actor': ['base_ang_vel', 'projected_gravity', 'command', 'joint_pos', 'joint_vel', 'actions']},
                _group_obs_term_cfgs={'actor': [
                    SimpleNamespace(noise=None, params={}),
                    SimpleNamespace(noise=None, params={}),
                    SimpleNamespace(noise=None, params={}),
                    SimpleNamespace(noise=None, params={'biased': True}),
                    SimpleNamespace(noise=None, params={}),
                    SimpleNamespace(noise=None, params={}),
                ]},
            ),
        )
        from supermimic.mdp.velocity import VelocityHeads
        ctx = SimContext.from_env(fake_env)
        slc = ctx.find('encoder_bias')
        self.assertEqual(slc, slice(1, 1 + J))
        norm_ctx = ctx.read(fake_env)
        torch.testing.assert_close(ctx.denormalize(norm_ctx, slc), bias_phys, atol=1e-6, rtol=1e-6)

        heads = VelocityHeads(fake_env)
        self.assertTrue(heads.joint_pos_biased)
        heads.bind_context(ctx, context_mode='compact')
        packed = torch.zeros(E, 13 + 2 * J)
        packed[:, 2] = 0.8; packed[:, 3] = 1.0
        obs_unbiased = heads.observation(packed, torch.zeros(E, J), torch.zeros(E, 3), context=None)
        obs_biased = heads.observation(packed, torch.zeros(E, J), torch.zeros(E, 3), context=norm_ctx)
        torch.testing.assert_close(obs_biased[:, 9:9 + J] - obs_unbiased[:, 9:9 + J], bias_phys, atol=1e-6, rtol=1e-6)

    def test_return_sampler_focus_keep_and_full_env_replay(self):
        torch.manual_seed(21)
        # 1. Exact frame <-> bin bijection on non-divisible (B=128, F=1247)
        B, F = 128, 1247
        probs = torch.full((B,), 1.0 / B)
        frames, bins = sample_frames_from_bins(probs, F, 4096)
        self.assertTrue(((frames >= 0) & (frames < F)).all())
        torch.testing.assert_close(frame_to_bin(frames, B, F), bins)

        # 2. ReturnSampler focuses on low-return bin and retains keep share after recovery
        sampler = ReturnSampler(bin_count=8, frame_count=80, max_step_reward=0.07, gamma=0.99, memory=64)
        # Bin 3 repeatedly fails with negative return (-2.0) while others stay at v_max (+7.0)
        bad_bins = torch.full((32,), 3, dtype=torch.long)
        sampler.accumulate_weighted(bad_bins, torch.full((32,), -2.0), torch.ones(32))
        dist_hard = sampler.flush()
        self.assertAlmostEqual(float(dist_hard.sum()), 1.0, places=5)
        # Bin 3 gets > 0.5/8 + 0.4 = 0.4625 of total probability
        self.assertGreater(float(dist_hard[3]), 0.45)

        # Now bin 3 is mastered (earns v_max for many episodes) -> focus equalizes, but keep (10%) remembers bin 3!
        for _ in range(10):
            sampler.accumulate_weighted(bad_bins, torch.full((32,), sampler.v_max), torch.ones(32))
            dist_after = sampler.flush()
        other_mean = float(torch.cat([dist_after[:3], dist_after[4:]]).mean())
        self.assertGreater(float(dist_after[3]), other_mean + 0.03)

        # State dict roundtrip
        s2 = ReturnSampler(bin_count=8, frame_count=80, max_step_reward=0.07, gamma=0.99, memory=64)
        s2.load_state_dict(sampler.state_dict())
        torch.testing.assert_close(s2.value, sampler.value)
        torch.testing.assert_close(s2.effort, sampler.effort)

        # 3. Full-env (100% envs, holdout_ids=[]) SequenceReplay & pretrain
        wm, _, starts = fixture(frame_dim=98)
        E, J = 4, 29
        rb = SequenceReplay(16, E, 'cpu')
        vals = {k: v[:, 0] for k, v in starts.items()}
        vals.update(
            action=torch.zeros(E, J),
            next_state=vals['state'],
            reward=torch.zeros(E),
            terminated=torch.zeros(E, dtype=torch.bool),
            truncated=torch.zeros(E, dtype=torch.bool),
            dynamics_valid=torch.ones(E, dtype=torch.bool),
            episode_id=torch.zeros(E, dtype=torch.long),
            **{
                'labels/feet_in_contact': torch.zeros(E, 2, dtype=torch.bool),
                'labels/self_collision_raw': torch.zeros(E),
                'next_task/observation_history': vals['task/observation_history'].clone(),
                'next_task/recovery_counter': torch.zeros(E),
            },
        )
        for _ in range(10):
            rb.add_values(vals)
        valid_all, _ = rb._valid_mask(8, [0, 1, 2, 3])
        self.assertEqual(valid_all.shape, (3, E))
        self.assertTrue(valid_all.all())

    def test_physical_group_mse_small_matmul_and_pure_pytorch_quats(self):
        from mjlab.utils.lab_api import math as mj_math
        from supermimic.core.batching import world_model_update
        from supermimic.core.rotations import (
            matrix_from_quat,
            matrix_to_quat,
            quat_apply,
            quat_apply_inverse,
            quat_conjugate,
            quat_mul,
            small_matmul,
            yaw_quat,
        )

        torch.manual_seed(31)
        # 1. Pure-PyTorch quaternion & matrix helpers match mjlab TorchScript ops
        q1 = torch.nn.functional.normalize(torch.randn(32, 4), dim=-1)
        q2 = torch.nn.functional.normalize(torch.randn(32, 4), dim=-1)
        v = torch.randn(32, 3)
        torch.testing.assert_close(quat_apply(q1, v), mj_math.quat_apply(q1, v), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(quat_apply_inverse(q1, v), mj_math.quat_apply_inverse(q1, v), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(quat_conjugate(q1), mj_math.quat_conjugate(q1), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(quat_mul(q1, q2), mj_math.quat_mul(q1, q2), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(matrix_from_quat(q1), mj_math.matrix_from_quat(q1), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(yaw_quat(q1), mj_math.yaw_quat(q1), atol=1e-6, rtol=1e-6)

        # Roundtrip R -> matrix_to_quat -> matrix_from_quat
        R1 = matrix_from_quat(q1)
        R2 = matrix_from_quat(q2)
        torch.testing.assert_close(matrix_from_quat(matrix_to_quat(R1)), R1, atol=1e-5, rtol=1e-5)
        # TF32-free small_matmul matches float64 product
        ref_prod = (R1.double() @ R2.double()).float()
        torch.testing.assert_close(small_matmul(R1, R2), ref_prod, atol=1e-6, rtol=1e-6)

        # 2. Per-group unweighted physical MSE monitoring in rollout_loss, task_rollout_loss, and world_model_update
        B, T, J, C = 4, 3, 12, 6
        wm = WorldModel(J, C, hidden=(16, 16), statistics_mode='running', dynamics_mode='gencoord', wm_loss_mode='bryson')
        state = torch.zeros(B, T, 13 + 2 * J)
        state[..., 2] = 0.8; state[..., 3] = 1.0
        next_state = state.clone()
        next_state[..., :3] += 0.02  # exact 0.02 m error per axis -> mse_root_pos = 4e-4
        next_state[..., 13:13 + J] += 0.1  # exact 0.1 rad error per joint -> mse_joint_pos = 1e-2
        next_state[..., 13 + J:] += 0.5  # exact 0.5 rad/s error per joint -> mse_joint_vel = 0.25
        window = {
            'state': state,
            'next_state': next_state,
            'action': torch.zeros(B, T, J),
            'context': torch.zeros(B, T, C),
            'labels/feet_in_contact': torch.zeros(B, T, 2),
            'labels/self_collision_raw': torch.zeros(B, T),
        }
        # Zero-init dynamics head predicts zero accel delta from zero velocity -> pred_state == state
        tot3, _, _ = rollout_loss(wm, window)
        tot2, stats = rollout_loss(wm, window, return_groups=True)
        torch.testing.assert_close(tot2, tot3)
        self.assertEqual(stats.shape, (6,))
        self.assertAlmostEqual(float(stats[2]), 4e-4, places=6)
        self.assertAlmostEqual(float(stats[3]), 0.0, places=6)
        self.assertAlmostEqual(float(stats[4]), 1e-2, places=6)
        self.assertAlmostEqual(float(stats[5]), 0.25, places=6)

        opt = torch.optim.Adam(wm.parameters(), lr=1e-4)
        loss_u, stats_u = world_model_update(
            wm, opt, window, lambda w: rollout_loss(wm, w, return_groups=True), microbatch=2, return_stats=True
        )
        torch.testing.assert_close(loss_u, tot2.detach())
        torch.testing.assert_close(stats_u, stats)

        wm_t, win_t, _ = fixture(frame_dim=98)
        tot_t, stats_t = task_rollout_loss(wm_t, win_t, return_groups=True)
        self.assertTrue(torch.isfinite(tot_t))
        self.assertEqual(stats_t.shape, (6,))


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
