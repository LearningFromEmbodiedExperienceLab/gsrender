import tempfile
import unittest
from pathlib import Path

import numpy as np

from gsrender.cameras import camera_to_world, opengl_forward, world_to_camera_cv
from gsrender.culling import (
    MeanGrid,
    capsule_ends,
    capsule_mask,
    frustum_mask,
    frustum_xz,
    gaussian_aabb,
    needs_recull,
    off_capsule,
    sphere_mask,
    cull_strategy,
    wedge_aabb,
)
from gsrender.grouping import GapGrouping, PackPlacement, ScatteredPlacement, group_by_gap, pack_offsets, scattered_offsets
from gsrender.viz.topdown import write_topdown_html


class CullTests(unittest.TestCase):
    def test_offsets_stay_inside_span(self):
        offsets = pack_offsets(8, 1.0, np.random.default_rng(0))
        self.assertEqual(offsets.shape, (8,))
        self.assertTrue(np.all(np.diff(offsets) >= 0))
        self.assertGreaterEqual(offsets[0], 0.0)
        self.assertLessEqual(offsets[-1], 1.0)

    def test_grid_skips_points_outside_the_wedge(self):
        import torch

        means = torch.tensor([[0.0, 0.0, -5.0], [0.0, 0.0, 5.0], [80.0, 0.0, 0.0]], dtype=torch.float32)
        grid = MeanGrid(means, cell=4.0)
        view = world_to_camera_cv(camera_to_world(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])))
        lo, hi = wedge_aabb(view[None, :, :], 65.0, 12.0, 15.0)
        indices = grid.indices_in_aabb(lo - 4.0, hi + 4.0)
        self.assertIn(0, indices.tolist())
        self.assertNotIn(2, indices.tolist())
        brute = frustum_mask(means, view[None, :, :], 65.0, 12.0, 15.0)
        gridded = frustum_mask(means, view[None, :, :], 65.0, 12.0, 15.0, indices)
        self.assertEqual(brute.tolist(), gridded.tolist())

    def test_frustum_keeps_the_forward_wedge(self):
        import torch

        view = world_to_camera_cv(camera_to_world(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])))
        means = torch.tensor(
            [
                [0.0, 0.0, -5.0],
                [0.0, 0.0, 5.0],
                [4.0, 0.0, -5.0],
                [0.0, 0.0, -20.0],
            ]
        )
        mask = frustum_mask(means, view[None, :, :], fov_deg=65.0, distance=12.0, pad_deg=15.0)
        self.assertEqual(mask.tolist(), [True, False, True, False])

    def test_gsplat_scene_keeps_the_masked_gaussians(self):
        import torch
        from gsrender.render import GsplatScene

        tensors = {
            "means": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            "quats": torch.zeros(3, 4),
            "scales": torch.ones(3, 3),
            "opacities": torch.tensor([0.2, 0.4, 0.6]),
            "colors": torch.zeros(3, 1, 3),
        }
        scene = GsplatScene(tensors)
        kept = scene[torch.tensor([True, False, True])]
        self.assertEqual(kept.num_gaussians, 2)
        self.assertEqual(kept.means[:, 0].tolist(), [0.0, 2.0])
        self.assertEqual(kept.opacities.shape, (2,))

    def test_strategies_match_the_helpers(self):
        positions = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
        self.assertEqual([group.tolist() for group in GapGrouping(10).groups(positions)], [[0, 1], [2]])
        offsets, span = PackPlacement(1.0, seed=0).offsets(4, duration=30, steps=10, dt=0.1, warmup=2)
        self.assertEqual(span, 1.0)
        self.assertEqual(offsets.shape, (4,))
        scattered, span = ScatteredPlacement().offsets(3, duration=10, steps=5, dt=1.0, warmup=1)
        np.testing.assert_allclose(scattered, [0.0, 2.5, 5.0])
        self.assertEqual(span, 5.0)
        self.assertEqual(cull_strategy("capsule", 10, 2, lateral=0.5).name, "capsule")
        self.assertEqual(cull_strategy("frustum", 10, 2, fov=65, frustum_pad=15).name, "frustum")

    def test_group_by_gap_splits_a_long_line(self):
        positions = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
        groups = group_by_gap(positions, gap=10.0)
        self.assertEqual([group.tolist() for group in groups], [[0, 1], [2]])

    def test_scattered_offsets_cover_the_path(self):
        offsets = scattered_offsets(5, 20.0)
        np.testing.assert_allclose(offsets, [0.0, 5.0, 10.0, 15.0, 20.0])
        self.assertEqual(float(offsets[-1] - offsets[0]), 20.0)

    def test_recull_triggers(self):
        anchor = np.zeros((2, 3))
        still = np.array([[0.5, 0.0, 0.0], [0.0, 0.4, 0.0]])
        self.assertFalse(needs_recull(still, anchor, slack=2.0, ended_now=False))
        drifted = np.array([[2.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertTrue(needs_recull(drifted, anchor, slack=2.0, ended_now=False))
        parked = np.array([[20.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        self.assertTrue(needs_recull(parked, parked, slack=2.0, ended_now=True))
        self.assertFalse(needs_recull(parked, parked, slack=2.0, ended_now=False))
        self.assertTrue(needs_recull(still, None, slack=2.0, ended_now=False))

    def test_box_covers_ten_metres_plus_slack(self):
        positions = np.array([[0.0, 0.0, 0.0]])
        forwards = np.array([[0.0, 0.0, -1.0]])
        lo, hi = gaussian_aabb(positions, forwards, view_radius=10.0, slack=2.0)
        self.assertLessEqual(lo[2], -10.0 - 12.0)
        self.assertGreaterEqual(hi[0], 12.0)
        self.assertLessEqual(lo[0], -12.0)

    def test_frustum_reaches_ten_metres_ahead(self):
        view = world_to_camera_cv(camera_to_world(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])))
        triangle = frustum_xz(view, 65.0, 10.0)
        np.testing.assert_allclose(triangle[0], [0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(triangle[1, 1], -10.0, places=5)
        self.assertAlmostEqual(triangle[2, 1], -10.0, places=5)
        self.assertGreater(triangle[2, 0], 0.0)
        self.assertLess(triangle[1, 0], 0.0)

    def test_topdown_html_contains_frustums(self):
        trajectory = {"samples": [
            {"t": 0.0, "T": [0, 0, 0], "R": [0, 0, 0, 1]},
            {"t": 1.0, "T": [0, 0, -1], "R": [0, 0, 0, 1]},
        ], "fov": 65.0}
        offsets = pack_offsets(4, 1.0, np.random.default_rng(0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "top.html"
            write_topdown_html(path, trajectory, offsets, steps=5, dt=0.1, view_radius=10.0, slack=2.0)
            text = path.read_text()
        self.assertIn("10 m", text)
        self.assertIn('"f":', text)
        self.assertEqual(text.count('"recull":'), 5)

    def test_sphere_keeps_the_slack_ball(self):
        import torch

        means = torch.tensor([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [0.0, 11.0, 0.0]])
        mask = sphere_mask(means, np.zeros((1, 3)), 10.0 + 2.0)
        self.assertEqual(mask.tolist(), [True, True, True])
        mask = sphere_mask(means, np.zeros((1, 3)), 10.0)
        self.assertEqual(mask.tolist(), [True, False, False])

    def test_capsule_follows_velocity_not_the_side(self):
        import torch

        starts = np.zeros((1, 3))
        velocity = np.array([[1.0, 0.0, 0.0]])
        ends = capsule_ends(starts, velocity, slack=2.0)
        means = torch.tensor([[1.0, 0.0, 0.0], [0.0, 10.4, 0.0], [0.0, 11.0, 0.0], [13.0, 0.0, 0.0]])
        mask = capsule_mask(means, starts, ends, radius=10.0 + 0.5)
        self.assertEqual(mask.tolist(), [True, True, False, False])
        direction = velocity / np.linalg.norm(velocity)
        self.assertFalse(off_capsule(np.array([[1.0, 0.4, 0.0]]), starts, direction, lateral=0.5))
        self.assertTrue(off_capsule(np.array([[1.0, 0.6, 0.0]]), starts, direction, lateral=0.5))

    def test_forward_is_opengl_look(self):
        view = world_to_camera_cv(camera_to_world(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])))
        np.testing.assert_allclose(opengl_forward(view), [0.0, 0.0, -1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
