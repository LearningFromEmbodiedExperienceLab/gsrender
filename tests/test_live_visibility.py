import unittest

import numpy as np
import torch

from gsrender.render import GsplatScene
from gsrender.visibility import CellVisibility


class CellVisibilityTests(unittest.TestCase):
    def test_reuse_motion_and_selective_teleport(self):
        # Two landmarks well outside each other's frustum, in one spatial cell.
        means = torch.tensor([[0., 0., 5.], [24., 0., 5.]])
        scene = GsplatScene(dict(
            means=means, scales=torch.full((2, 3), 0.05), quats=torch.zeros(2, 4),
            opacities=torch.ones(2), colors=torch.zeros(2, 1, 3),
        ))
        planes = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
                           [0, 0, 1], [0, 0, -1]], dtype=np.float32)
        planes /= np.linalg.norm(planes, axis=1, keepdims=True)
        cache = CellVisibility(scene, planes, np.array([0, 0, 0, 0, -0.05, 10]), 5., 2)
        eyes = np.zeros((2, 3), dtype=np.float32)
        rotations = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1))
        first = cache.subset_for([0, 1], eyes, rotations)
        torch.testing.assert_close(first.means, means[:1])

        eyes[:, 0] += 0.4
        self.assertIs(cache.subset_for([0, 1], eyes, rotations), first)
        eyes[1, 0] = 24.
        selected = cache.subset_for([1], eyes[1:], rotations[1:])
        torch.testing.assert_close(selected.means, means[1:])
        torch.testing.assert_close(cache.subset_for([0, 1], eyes, rotations).means, means)

        fresh = CellVisibility(scene, planes, cache.offsets, 5., 2)
        eyes[0] = [24, 0, 14]
        away = fresh.subset_for([0], eyes[:1], rotations[:1])
        self.assertEqual(away.num_gaussians, 0)
        rotations[0] = np.diag([-1, 1, -1])
        turned = fresh.subset_for([0], eyes[:1], rotations[:1])
        torch.testing.assert_close(turned.means, means[1:])
