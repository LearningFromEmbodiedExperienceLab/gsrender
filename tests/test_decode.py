import unittest

import numpy as np

from gsrender.lcc2 import load_lcc2, lod_summary
from gsrender.paths import REPO
from gsrender.sog import decode_sog, rotate_z_up_to_y_up, slice_gaussians

LCC2 = REPO / "render2" / "香港第二次.lcc2"
SOG = REPO / "render2" / "data" / "3dgs" / "0_0.sog"


class DecodeTests(unittest.TestCase):
    def test_lod_table_matches_index(self):
        index = load_lcc2(LCC2)
        rows = lod_summary(index)
        self.assertEqual(index.total_levels, 8)
        self.assertEqual(rows[-1][0], 7)
        self.assertEqual(rows[0][2], index.lod_splats[0])
        self.assertEqual(rows[-1][2], index.lod_splats[-1])

    def test_coarsest_sog_decodes(self):
        gaussians = decode_sog(SOG)
        self.assertEqual(gaussians.means.shape, (384251, 3))
        self.assertTrue(np.isfinite(gaussians.means).all())
        self.assertTrue(np.isfinite(gaussians.scales).all())
        self.assertTrue(np.all(gaussians.scales > 0))
        norms = np.linalg.norm(gaussians.quats_xyzw, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))
        sliced = slice_gaussians(gaussians, 0, 10)
        self.assertEqual(sliced.means.shape[0], 10)
        yup = rotate_z_up_to_y_up(sliced)
        self.assertTrue(np.allclose(yup.means[:, 0], sliced.means[:, 0]))
        self.assertTrue(np.allclose(yup.means[:, 1], sliced.means[:, 2]))
        self.assertTrue(np.allclose(yup.means[:, 2], -sliced.means[:, 1]))


if __name__ == "__main__":
    unittest.main()
