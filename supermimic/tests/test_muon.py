"""Numerical and capture contracts for the optional WM Muon implementation."""
import copy
import unittest

import torch
from torch import nn

from supermimic.core.cuda_graph import CapturedUpdate, graph_state
from supermimic.core.optimizers import (
    CompositeOptimizer, _batched_orthogonalize, restore_optimizer, set_lr,
)


@unittest.skipUnless(hasattr(torch.optim, 'Muon'), 'PyTorch Muon required')
class TestBatchedMuon(unittest.TestCase):
    def test_shapes_and_independent_norms(self):
        from torch.optim._muon import _zeropower_via_newtonschulz

        torch.manual_seed(54)
        for shape in ((32, 32), (16, 32), (32, 16)):
            matrices = [torch.zeros(shape), torch.randn(shape), 1000 * torch.randn(shape)]
            group = torch.optim.Muon(matrices).param_groups[0]
            expected = torch.stack([_zeropower_via_newtonschulz(
                x, group['ns_coefficients'], group['ns_steps'], group['eps']) for x in matrices])
            torch.testing.assert_close(_batched_orthogonalize(matrices, group), expected)

    def check_steps(self, device, capture):
        torch.manual_seed(42)
        reference = nn.ParameterList([nn.Parameter(torch.randn(*shape, device=device))
                                      for shape in ((32, 32), (32, 32), (32, 16), (32, 32))])
        candidate = copy.deepcopy(reference)

        def make(params, batched):
            lr = torch.tensor(.003, device=device) if batched and capture else .003
            return CompositeOptimizer([torch.optim.Muon(params, lr=lr, adjust_lr_fn='match_rms_adamw')],
                                      batch_muon=batched)

        native, opt = make(reference, False), make(candidate, True)

        def update(model, optimizer, grads):
            for p, grad in zip(model, grads, strict=True):
                p.grad = grad
            optimizer.step()
            return model[0].detach()

        step = lambda grads: update(candidate, opt, grads)
        if capture:
            step = CapturedUpdate(step, lambda: graph_state([candidate], [opt]))
        for i, lr in enumerate((.003, .002, .001, .0005, 0., .0001)):
            grads = [torch.randn_like(p) for p in reference]
            grads[-1] = None
            before = candidate[0].detach().clone()
            set_lr(native, lr)
            set_lr(opt, lr)
            update(reference, native, grads)
            step(grads)
            if lr == 0:
                torch.testing.assert_close(candidate[0], before, rtol=0, atol=0)
            for p, q in zip(reference, candidate, strict=True):
                torch.testing.assert_close(p, q, rtol=1e-5, atol=2e-6)
            if i == 1:
                restore_optimizer(opt, copy.deepcopy(native.state_dict()))
        if capture:
            self.assertTrue(step.captured)
        self.assertNotIn(candidate[-1], opt.optimizers[0].state)
        for p, q in zip(reference, candidate, strict=True):
            if p.grad is not None:
                torch.testing.assert_close(native.optimizers[0].state[p]['momentum_buffer'],
                                           opt.optimizers[0].state[q]['momentum_buffer'])

    def test_mixed_shapes_and_resume(self):
        self.check_steps('cpu', False)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_capture(self):
        self.check_steps('cuda', True)
