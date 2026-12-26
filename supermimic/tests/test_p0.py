"""Regression checks for rollout staging and PartyMimic-style capture."""
import copy
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from supermimic.core.batching import accumulate_imagination
from supermimic.core.cuda_graph import CapturedUpdate, graph_state
from supermimic.core.imagination import ValueModel, freeze_parameters, survival_weights
from supermimic.core.optimizers import build_optimizer, restore_optimizer, set_lr
from supermimic.core.task_model import TaskHeads, TaskImagination
from supermimic.tests.test_task_model import fixture


class TestP0(unittest.TestCase):
    def test_resume_retains_batching_but_not_diagnostic_timing(self):
        from supermimic.train_fast import arguments
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'last.pt'
            torch.save(dict(fast_schema=3, initialization='warm_start', update=10,
                            config=dict(actor_microbatch=2048, wm_microbatch=512,
                                        profile_stages=True, compile_chunk=2)), path)
            args = ['--resume', str(path), '--output', tmp, '--cuda-graphs']
            options, _ = arguments(args)
            self.assertEqual((options.actor_microbatch, options.wm_microbatch, options.compile_chunk),
                             (2048, 512, 2))
            self.assertFalse(options.profile_stages)
            options, _ = arguments(args + ['--actor-microbatch', '1024'])
            self.assertEqual(options.actor_microbatch, 1024)

    def test_survival_gradient_at_zero(self):
        x = torch.tensor([[0., .8], [.5, 0.], [.2, 0.]], requires_grad=True)
        reference = x.cumprod(0)
        actual = survival_weights(x, True)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                                   torch.autograd.grad(reference.sum(), x)[0])

    def test_bootstrap_and_uneven_microbatches(self):
        torch.manual_seed(73)
        wm, _, starts = fixture()
        actor = nn.Sequential(nn.Linear(392, 29), nn.Tanh())
        critic = ValueModel(wm.input_mean.numel())
        nn.init.normal_(critic.net[-1].weight, std=.01)
        heads = SimpleNamespace(max_episode_steps=250, dt=.02, heading_stiffness=.5, yaw_range=(-1, 1))
        heads.command = lambda state, task: TaskHeads.command(heads, state, task)
        engine = TaskImagination(wm, actor, nn.Identity(), critic, heads, horizon=3, precision='fp32')
        engine.action_start = 69
        with freeze_parameters(wm, critic):
            ref = engine(starts)
            self.assertFalse(ref['critic_inputs'].requires_grad)
            # Zero task head makes reward constant. Only bootstrap can train the actor.
            (-ref['objective']).backward()
            grads = [p.grad.clone() for p in actor.parameters()]
            self.assertGreater(grads[0].abs().sum().item(), 0.)
            actor.zero_grad(set_to_none=True)
            out = accumulate_imagination(engine, starts, actor, 3)
            for k, v in out.items():
                torch.testing.assert_close(v, ref[k], rtol=1e-4, atol=5e-5)
            for p, grad in zip(actor.parameters(), grads):
                torch.testing.assert_close(p.grad, grad, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.optim, 'Muon'), 'CUDA Muon required')
    def test_graph_lr_and_resume(self):
        torch.manual_seed(17)
        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16), nn.Linear(16, 4)).cuda()
        reference = copy.deepcopy(model)
        native = build_optimizer(reference, .001)
        opt = build_optimizer(model, .001, capturable=True)
        restore_optimizer(opt, copy.deepcopy(native.state_dict()))

        def update(net, optimizer, x):
            optimizer.zero_grad(set_to_none=True)
            loss = net(x).square().mean()
            loss.backward()
            optimizer.step()
            return loss.detach()

        graph = CapturedUpdate(lambda x: update(model, opt, x), lambda: graph_state([model], [opt]))
        for lr in [.001, .001, .001, .001, 0., .0001]:
            x = torch.randn(32, 16, device='cuda')
            before = model[1].weight.detach().clone()
            set_lr(native, lr)
            set_lr(opt, lr)
            update(reference, native, x)
            graph(x)
            if lr == 0.:
                self.assertTrue(graph.captured)
                torch.testing.assert_close(model[1].weight, before, rtol=0, atol=0)
            for actual, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        restore_optimizer(native, copy.deepcopy(opt.state_dict()))
        self.assertTrue(all(isinstance(g['lr'], float) for g in native.param_groups))
        self.assertFalse(native.param_groups[0]['capturable'])
