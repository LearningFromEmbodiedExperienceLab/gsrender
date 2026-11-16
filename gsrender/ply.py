"""Write an INRIA / SuperSplat 3DGS PLY (binary little-endian, DC only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gsrender.sog import Gaussians

HEADER = """ply
format binary_little_endian 1.0
comment converted from XGRIDS LCC2 SOG
element vertex {count}
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
"""


def _logit(opacity: np.ndarray) -> np.ndarray:
    clipped = np.clip(opacity, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def write_ply(path: Path, gaussians: Gaussians) -> None:
    count = int(gaussians.means.shape[0])
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"),
            ("scale_1", "<f4"),
            ("scale_2", "<f4"),
            ("rot_0", "<f4"),
            ("rot_1", "<f4"),
            ("rot_2", "<f4"),
            ("rot_3", "<f4"),
        ]
    )
    vertices = np.empty(count, dtype=dtype)
    vertices["x"] = gaussians.means[:, 0]
    vertices["y"] = gaussians.means[:, 1]
    vertices["z"] = gaussians.means[:, 2]
    vertices["f_dc_0"] = gaussians.sh_dc[:, 0]
    vertices["f_dc_1"] = gaussians.sh_dc[:, 1]
    vertices["f_dc_2"] = gaussians.sh_dc[:, 2]
    vertices["opacity"] = _logit(gaussians.opacities)
    ln_scale = np.log(np.clip(gaussians.scales, 1e-12, None))
    vertices["scale_0"] = ln_scale[:, 0]
    vertices["scale_1"] = ln_scale[:, 1]
    vertices["scale_2"] = ln_scale[:, 2]
    # INRIA / SuperSplat: rot_0 = w, rot_1..3 = xyz
    vertices["rot_0"] = gaussians.quats_xyzw[:, 3]
    vertices["rot_1"] = gaussians.quats_xyzw[:, 0]
    vertices["rot_2"] = gaussians.quats_xyzw[:, 1]
    vertices["rot_3"] = gaussians.quats_xyzw[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(HEADER.format(count=count).encode("ascii"))
        handle.write(vertices.tobytes())


def read_ply(path: Path) -> Gaussians:
    raw = path.read_bytes()
    marker = b"end_header\n"
    split = raw.find(marker)
    if split < 0:
        raise ValueError(f"{path} is not a PLY with an ASCII header")
    header = raw[: split + len(marker)].decode("ascii")
    count = None
    names: list[str] = []
    for line in header.splitlines():
        if line.startswith("element vertex"):
            count = int(line.split()[-1])
        elif line.startswith("property float"):
            names.append(line.split()[-1])
    if count is None:
        raise ValueError("PLY missing element vertex count")
    needed = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    if any(name not in names for name in needed):
        raise ValueError(f"{path} is missing 3DGS properties {needed}")
    dtype = np.dtype([(name, "<f4") for name in names])
    vertices = np.frombuffer(raw[split + len(marker) :], dtype=dtype, count=count)
    logit = vertices["opacity"]
    opacity = 1.0 / (1.0 + np.exp(-logit))
    quats = np.column_stack([vertices["rot_1"], vertices["rot_2"], vertices["rot_3"], vertices["rot_0"]])
    scales = np.exp(np.column_stack([vertices["scale_0"], vertices["scale_1"], vertices["scale_2"]]))
    return Gaussians(
        means=np.column_stack([vertices["x"], vertices["y"], vertices["z"]]).copy(),
        scales=scales.copy(),
        quats_xyzw=quats.copy(),
        opacities=opacity.astype(np.float32, copy=True),
        sh_dc=np.column_stack([vertices["f_dc_0"], vertices["f_dc_1"], vertices["f_dc_2"]]).copy(),
    )
