import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from gsrender.decode import decode_lod
from gsrender.lcc2 import load_lcc2, lod_summary


class DecodeTests(unittest.TestCase):
    def test_lod_index_and_sog_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node = {
                "data": {"3dgs": {"name": 0, "start": 0, "count": 1}},
                "boundingBox": {"min": [0, 0, 0], "max": [1, 1, 1]},
            }
            index = root / "test.lcc2"
            index.write_text(json.dumps({
                "version": "0.0.1", "totalLevels": 1,
                "root": {"splatFiles": ["chunk.sog"], "child": {"0": node}},
            }))
            meta = {
                "version": 2, "count": 1,
                "means": {"mins": [0, 0, 1], "maxs": [0, 0, 1], "files": ["low.png", "high.png"]},
                "quats": {"files": ["quats.png"]},
                "scales": {"files": ["scales.png"], "codebook": [0] * 256},
                "sh0": {"files": ["color.png"], "codebook": [0] * 256},
            }
            with ZipFile(root / "chunk.sog", "w") as archive:
                archive.writestr("meta.json", json.dumps(meta))
                for file in ("low.png", "high.png", "quats.png", "scales.png", "color.png"):
                    png = io.BytesIO()
                    Image.new("RGBA", (1, 1), (128, 128, 128, 252)).save(png, format="PNG")
                    archive.writestr(file, png.getvalue())
            scene = load_lcc2(index)
            self.assertEqual(lod_summary(scene), [(0, 1, 1)])
            decoded = decode_lod(scene, 0, y_up=False)
            np.testing.assert_allclose(decoded.means, [[0, 0, np.expm1(1)]])
            np.testing.assert_allclose(np.linalg.norm(decoded.quats_xyzw, axis=1), [1])
