import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gsrender.cameras import (
    interpolate_pose,
    load_trajectory,
    pinhole_matrix,
    poses_for_video,
    sample_random_poses,
    trajectory_time_at_frame,
    video_frame_count,
    world_to_camera_cv,
    camera_to_world,
)
from gsrender.ply import read_ply, write_ply
from gsrender.sog import Gaussians


class CameraTests(unittest.TestCase):
    def test_frame_times_match_viewer(self):
        self.assertEqual(video_frame_count(2.0, 30, 1.0), 60)
        self.assertAlmostEqual(trajectory_time_at_frame(0, 30, 1.0, 2.0), 0.0)
        self.assertAlmostEqual(trajectory_time_at_frame(30, 30, 1.0, 2.0), 1.0)
        self.assertAlmostEqual(trajectory_time_at_frame(59, 30, 1.0, 2.0), 59 / 30)

    def test_interpolate_and_cv_view(self):
        samples = [
            {"t": 0.0, "T": [0.0, 0.0, 0.0], "R": [0.0, 0.0, 0.0, 1.0]},
            {"t": 2.0, "T": [10.0, 0.0, 0.0], "R": [0.0, 0.0, 0.0, 1.0]},
        ]
        pos, quat = interpolate_pose(samples, 1.0)
        np.testing.assert_allclose(pos, [5.0, 0.0, 0.0])
        np.testing.assert_allclose(quat, [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        w2c = world_to_camera_cv(camera_to_world(pos, quat))
        np.testing.assert_allclose(w2c @ np.array([5.0, 0.0, 0.0, 1.0]), [0.0, 0.0, 0.0, 1.0], atol=1e-6)
        # OpenGL look -Z becomes OpenCV +Z after diag(1,-1,-1,1)
        np.testing.assert_allclose(w2c @ np.array([5.0, 0.0, -1.0, 1.0]), [0.0, 0.0, 1.0, 1.0], atol=1e-6)

    def test_pinhole_and_json(self):
        k = pinhole_matrix(1280, 720, 65.0)
        fy = 0.5 * 720 / math.tan(math.radians(65.0) / 2.0)
        self.assertAlmostEqual(k[1, 1], fy)
        self.assertAlmostEqual(k[0, 2], 640.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "traj.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "coordinateSystem": "y-up",
                        "units": "scene",
                        "fov": 65,
                        "near": 0.05,
                        "far": 10000,
                        "samples": [
                            {"t": 0.0, "T": [0, 1, 2], "R": [0, 0, 0, 1]},
                            {"t": 1.0, "T": [0, 1, 2], "R": [0, 0, 0, 1]},
                        ],
                    }
                )
            )
            data = load_trajectory(path)
            views, times = poses_for_video(data, 30, 1.0)
            self.assertEqual(len(times), 30)
            self.assertEqual(views.shape, (30, 4, 4))
            sampled, sample_times = sample_random_poses(data, 8, np.random.default_rng(0))
            self.assertEqual(sampled.shape, (8, 4, 4))
            self.assertEqual(sample_times.shape, (8,))
            self.assertTrue(np.all(sample_times >= 0) and np.all(sample_times <= 1.0))

    def test_ply_roundtrip(self):
        gaussians = Gaussians(
            means=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
            scales=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
            quats_xyzw=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            opacities=np.array([0.7], dtype=np.float32),
            sh_dc=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.ply"
            write_ply(path, gaussians)
            loaded = read_ply(path)
        np.testing.assert_allclose(loaded.means, gaussians.means, atol=1e-5)
        np.testing.assert_allclose(loaded.scales, gaussians.scales, atol=1e-5)
        np.testing.assert_allclose(loaded.quats_xyzw, gaussians.quats_xyzw, atol=1e-5)
        np.testing.assert_allclose(loaded.opacities, gaussians.opacities, atol=1e-4)
        np.testing.assert_allclose(loaded.sh_dc, gaussians.sh_dc, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
