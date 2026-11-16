import tempfile
import unittest
from pathlib import Path

import numpy as np

from gsrender.mesh import (
    merge_chunks,
    read_triangle_ply,
    weld_vertices,
    write_binary_stl,
    write_triangle_ply,
    y_up_to_z_up,
    z_up_to_y_up,
)


def _triangle(path: Path, vertices: np.ndarray) -> None:
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    write_triangle_ply(path, vertices.astype(np.float32), faces, "test")


class MeshMergeTests(unittest.TestCase):
    def test_ply_roundtrip(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tri.ply"
            write_triangle_ply(path, vertices, faces, "test")
            loaded_v, loaded_f = read_triangle_ply(path)
        np.testing.assert_allclose(loaded_v, vertices, atol=1e-6)
        np.testing.assert_array_equal(loaded_f, faces)

    def test_y_up_matches_viewer_rotation(self):
        points = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        rotated = z_up_to_y_up(points)
        np.testing.assert_allclose(rotated, [[1.0, 3.0, -2.0]])
        np.testing.assert_allclose(y_up_to_z_up(rotated), points)

    def test_merge_offsets_indices_and_welds_seam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _triangle(root / "a.ply", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32))
            # Second chunk repeats the first edge within 0.1 mm and adds a new vertex.
            _triangle(root / "b.ply", np.array([[0.00005, 0, 0], [1.00004, 0, 0], [0, 0, 1]], dtype=np.float32))
            raw_v, raw_f = merge_chunks(sorted(root.glob("*.ply")), y_up=False, weld=0)
            welded_v, welded_f = merge_chunks(sorted(root.glob("*.ply")), y_up=False, weld=1e-4)
        self.assertEqual(raw_v.shape[0], 6)
        np.testing.assert_array_equal(raw_f[1], [3, 4, 5])
        self.assertEqual(welded_v.shape[0], 4)
        self.assertEqual(welded_f.shape[0], 2)
        self.assertTrue(np.all(welded_f < welded_v.shape[0]))

    def test_weld_drops_collapsed_face(self):
        vertices = np.array([[0, 0, 0], [0.00001, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        welded_v, welded_f = weld_vertices(vertices, faces, 1e-4)
        self.assertEqual(welded_f.shape[0], 0)
        self.assertEqual(welded_v.shape[0], 0)

    def test_stl_triangle_count(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tri.stl"
            write_binary_stl(path, vertices, faces)
            raw = path.read_bytes()
        self.assertEqual(int.from_bytes(raw[80:84], "little"), 1)
        self.assertEqual(len(raw), 80 + 4 + 50)


if __name__ == "__main__":
    unittest.main()
