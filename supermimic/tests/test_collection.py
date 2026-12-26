"""Device running statistics and fixed-shape collection capture."""
import unittest

import torch

from supermimic.core.cuda_graph import CapturedUpdate, graph_state
from supermimic.core.normalization import RunningNorm
from supermimic.core.policy import _CudaGraphEmpiricalNormalization


class CollectionTests(unittest.TestCase):
    def compare_norms(self, device):
        torch.manual_seed(761)
        ref_actor = _CudaGraphEmpiricalNormalization([8], until=37).to(device)
        actor = _CudaGraphEmpiricalNormalization([8], until=37).to(device)
        ref_frame = RunningNorm(8, max_count=23).to(device)
        frame = RunningNorm(8, max_count=23).to(device)
        ref_state = RunningNorm(8, max_count=39).to(device)
        state = RunningNorm(8, max_count=39).to(device)
        state.device_updates = True

        def update(data):
            obs, x, valid = data
            actor.update_device(obs)
            frame.update_device(x, valid)
            state.update(obs)
            return actor(obs)

        actor.eval()
        ref_actor.eval()
        step = CapturedUpdate(update, lambda: graph_state([actor, frame, state], []))
        for n in (0, 3, 6, 2, 0, 8, 7, 2):
            obs = torch.randn(8, 8, device=device)
            x = torch.randn_like(obs)
            valid = torch.arange(8, device=device) < n
            x[~valid] = float('nan')
            ref_actor.update(obs)
            ref_frame.update(x[valid])
            ref_state.update(obs)
            result = step((obs, x, valid))
            torch.testing.assert_close(result, ref_actor(obs))
            for ref, actual in ((ref_actor, actor), (ref_frame, frame), (ref_state, state)):
                torch.testing.assert_close(actual.state_dict(), ref.state_dict())
        self.assertEqual(step.captured, device == 'cuda')
        restored = RunningNorm(8).to(device)
        restored.load_state_dict(frame.state_dict())
        torch.testing.assert_close(restored.state_dict(), ref_frame.state_dict())

    def test_masked_statistics(self):
        self.compare_norms('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_collection_graph_updates(self):
        self.compare_norms('cuda')
