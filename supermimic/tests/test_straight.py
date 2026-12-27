import unittest
from unittest.mock import patch

import numpy as np
import torch

from supermimic.adapters.straight_command import StraightPractice, UniformVelocityCommand
from supermimic.straight import StraightHold


class StraightTests(unittest.TestCase):
    def test_rotated_line_wrap_reset_and_passthrough(self):
        command = torch.tensor([[1., 0., 0.], [-1., 0., 0.], [1., .2, 0.],
                                [1., 0., .3], [0., 0., 0.], [1., 0., 0.]])
        pos = torch.zeros(6, 2)
        yaw = torch.full((6,), torch.pi/2)
        hold = StraightHold(torch)
        torch.testing.assert_close(hold(command, pos, yaw), command)
        pos[:, 0] = -.2
        output = hold(command, pos, yaw, reset=torch.arange(6) == 5)
        torch.testing.assert_close(output[0], torch.tensor([1., -.2, -.2]))
        torch.testing.assert_close(output[1], torch.tensor([-1., -.2, .2]))
        torch.testing.assert_close(output[2:], command[2:])
        # A turn or recovery ends a segment. Returning to straight motion
        # must start from the current pose.
        hold(command, pos, yaw, enabled=False)
        torch.testing.assert_close(hold(command, pos, yaw), command)
        yaw.fill_(torch.pi-.01)
        hold(command, pos, yaw, reset=True)
        output = hold(command, pos, -yaw)
        self.assertAlmostEqual(output[0, 2].item(), -.02, places=5)

    def test_native_numpy_matches_batched_torch(self):
        native, batch = StraightHold(np), StraightHold(torch)
        for vx, y in [(1., 0.), (1., .23), (1., -8.), (-1., 1.), (-1., .4)]:
            args = (np.array([vx, 0., 0.]), np.array([0., y]), np.array(.1))
            actual = native(*args)
            expected = batch(*(torch.from_numpy(a)[None] for a in args))[0]
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6)
            self.assertLessEqual(abs(actual[1]), .65)
            self.assertLessEqual(abs(actual[2]), 1.)

    def test_practice_excludes_holdout_heading_and_stand(self):
        term = object.__new__(StraightPractice)
        term.is_heading_env = torch.tensor([False, True, False, False, False])
        term.is_standing_env = torch.tensor([False, False, True, False, False])
        raw = torch.tensor([[1., .4, .2]]).repeat(5, 1)
        term.vel_command_b = raw.clone()
        with patch.object(UniformVelocityCommand, '_resample_command'):
            term._resample_command(torch.arange(5))
            torch.testing.assert_close(term.vel_command_b, raw)
            term.enable([0, 1, 2, 3], 1.)
            term._resample_command(torch.tensor([1, 2, 3, 4]))
            raw[3, 1:] = 0.
            torch.testing.assert_close(term.vel_command_b, raw)
