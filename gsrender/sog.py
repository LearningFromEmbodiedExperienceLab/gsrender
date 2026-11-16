"""Decode PlayCanvas / XGRIDS SOG v2 zip archives to Gaussian attributes."""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814
SQRT2 = math.sqrt(2.0)


@dataclass
class Gaussians:
    means: np.ndarray  # (N, 3)
    scales: np.ndarray  # (N, 3) linear
    quats_xyzw: np.ndarray  # (N, 4)
    opacities: np.ndarray  # (N,) linear
    sh_dc: np.ndarray  # (N, 3)


def _codebook(values: list[object]) -> np.ndarray:
    data = list(values)
    if data and data[0] is None:
        nxt = float(data[1])
        last = float(data[255])
        data[0] = nxt + (nxt - last) / 255.0
    table = np.array([float(v) for v in data], dtype=np.float32)
    if table.shape != (256,):
        raise ValueError("SOG codebook must have 256 entries")
    return table


def _pixels(archive: zipfile.ZipFile, name: str, count: int) -> np.ndarray:
    image = Image.open(io.BytesIO(archive.read(name)))
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[..., None]
    if array.shape[-1] == 3:
        pad = np.full((*array.shape[:2], 1), 255, dtype=array.dtype)
        array = np.concatenate([array, pad], axis=-1)
    flat = array.reshape(-1, array.shape[-1])
    if flat.shape[0] < count:
        raise ValueError(f"{name} has {flat.shape[0]} pixels but meta.count is {count}")
    return flat[:count].astype(np.uint8, copy=False)


def _decode_positions(lo: np.ndarray, hi: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    code = lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)
    t = code.astype(np.float32) / 65535.0
    value = mins + (maxs - mins) * t
    return np.sign(value) * np.expm1(np.abs(value))


def _decode_quats_v2(pixels: np.ndarray) -> np.ndarray:
    abc = (pixels[:, :3].astype(np.float32) / 255.0 - 0.5) * SQRT2
    rest = np.sqrt(np.clip(1.0 - np.sum(abc * abc, axis=1), 0.0, None))
    tag = pixels[:, 3]
    quat = np.empty((pixels.shape[0], 4), dtype=np.float32)
    # decode_quat_sog returns xyzw.
    m252 = tag == 252
    m253 = tag == 253
    m254 = tag == 254
    m255 = tag == 255
    quat[m252] = np.column_stack([abc[m252, 0], abc[m252, 1], abc[m252, 2], rest[m252]])
    quat[m253] = np.column_stack([rest[m253], abc[m253, 1], abc[m253, 2], abc[m253, 0]])
    quat[m254] = np.column_stack([abc[m254, 1], rest[m254], abc[m254, 2], abc[m254, 0]])
    quat[m255] = np.column_stack([abc[m255, 1], abc[m255, 2], rest[m255], abc[m255, 0]])
    invalid = ~(m252 | m253 | m254 | m255)
    if np.any(invalid):
        quat[invalid] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    quat /= np.clip(norm, 1e-8, None)
    return quat


def decode_sog(path: Path) -> Gaussians:
    with zipfile.ZipFile(path) as archive:
        meta = json.loads(archive.read("meta.json"))
        version = int(meta.get("version", 1))
        if version != 2:
            raise ValueError(f"{path.name}: only SOG v2 is implemented (got {version})")
        count = int(meta["count"])
        means_meta = meta["means"]
        mins = np.array(means_meta["mins"], dtype=np.float32)
        maxs = np.array(means_meta["maxs"], dtype=np.float32)
        means_files = means_meta["files"]
        lo = _pixels(archive, means_files[0], count)[:, :3]
        hi = _pixels(archive, means_files[1], count)[:, :3]
        means = _decode_positions(lo, hi, mins, maxs)

        scale_bytes = _pixels(archive, meta["scales"]["files"][0], count)[:, :3]
        scale_codebook = _codebook(meta["scales"]["codebook"])
        ln_scale = scale_codebook[scale_bytes]
        scales = np.exp(ln_scale)

        quats = _decode_quats_v2(_pixels(archive, meta["quats"]["files"][0], count))

        sh0 = _pixels(archive, meta["sh0"]["files"][0], count)
        sh_codebook = _codebook(meta["sh0"]["codebook"])
        sh_dc = sh_codebook[sh0[:, :3]]
        opacities = sh0[:, 3].astype(np.float32) / 255.0
    return Gaussians(means=means, scales=scales, quats_xyzw=quats, opacities=opacities, sh_dc=sh_dc)


def slice_gaussians(gaussians: Gaussians, start: int, count: int) -> Gaussians:
    end = gaussians.means.shape[0] if count < 0 else start + count
    if start < 0 or end > gaussians.means.shape[0] or start >= end:
        raise ValueError(f"range [{start}, {end}) is outside {gaussians.means.shape[0]} splats")
    sl = slice(start, end)
    return Gaussians(
        means=gaussians.means[sl],
        scales=gaussians.scales[sl],
        quats_xyzw=gaussians.quats_xyzw[sl],
        opacities=gaussians.opacities[sl],
        sh_dc=gaussians.sh_dc[sl],
    )


def concat_gaussians(parts: list[Gaussians]) -> Gaussians:
    return Gaussians(
        means=np.concatenate([part.means for part in parts], axis=0),
        scales=np.concatenate([part.scales for part in parts], axis=0),
        quats_xyzw=np.concatenate([part.quats_xyzw for part in parts], axis=0),
        opacities=np.concatenate([part.opacities for part in parts], axis=0),
        sh_dc=np.concatenate([part.sh_dc for part in parts], axis=0),
    )


def rotate_z_up_to_y_up(gaussians: Gaussians) -> Gaussians:
    """Match the scene-viewer: rotate the whole scene by -π/2 about X."""
    x, y, z = gaussians.means[:, 0], gaussians.means[:, 1], gaussians.means[:, 2]
    means = np.column_stack([x, z, -y]).astype(np.float32)
    # q_rx(-90°) * q, with xyzw storage.
    half = math.sin(-math.pi / 4.0)
    qw = math.cos(-math.pi / 4.0)
    qx, qy, qz = half, 0.0, 0.0
    xq, yq, zq, wq = (gaussians.quats_xyzw[:, i] for i in range(4))
    quats = np.column_stack(
        [
            qw * xq + qx * wq + qy * zq - qz * yq,
            qw * yq - qx * zq + qy * wq + qz * xq,
            qw * zq + qx * yq - qy * xq + qz * wq,
            qw * wq - qx * xq - qy * yq - qz * zq,
        ]
    ).astype(np.float32)
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats /= np.clip(norm, 1e-8, None)
    return Gaussians(
        means=means,
        scales=gaussians.scales,
        quats_xyzw=quats,
        opacities=gaussians.opacities,
        sh_dc=gaussians.sh_dc,
    )
