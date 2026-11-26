"""Portable scene manifests and Z-up terrain export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from gsrender.cameras import load_trajectory, quat_xyzw_to_matrix
from gsrender.mesh import merge_chunks, weld_vertices, write_metadata, write_triangle_ply, y_up_to_z_up


@dataclass(frozen=True)
class SceneBundle:
    root: Path
    world_from_source: tuple[float, ...]
    mesh_chunks: tuple[Path, ...]
    cloud: Path | None
    render_cloud: Path | None

    @classmethod
    def load(cls, manifest: Path) -> SceneBundle:
        root = manifest.resolve().parent
        data = json.loads(manifest.read_text())
        if (data.get("version"), data.get("coordinateSystem"), data.get("units")) != (1, "z-up", "meters"):
            raise ValueError("Expected a version 1 Z-up scene in meters")

        def asset(name: str) -> Path:
            if not isinstance(name, str) or not name or Path(name).is_absolute():
                raise ValueError("Scene asset paths must be relative to the manifest")
            path = (root / name).resolve()
            if not path.is_relative_to(root) or path == root:
                raise ValueError(f"Scene asset escapes the bundle: {name}")
            if not path.is_file():
                raise ValueError(f"Scene asset is missing: {name}")
            return path

        transform = tuple(data["worldFromSource"])
        if len(transform) != 7 or not all(map(math.isfinite, transform)):
            raise ValueError("worldFromSource must contain finite XYZ and XYZW values")
        if not math.isclose(sum(q * q for q in transform[3:]), 1.0, abs_tol=1e-6):
            raise ValueError("worldFromSource quaternion must be unit length")
        cloud = asset(data["cloud"]) if data.get("cloud") else None
        render_cloud = asset(data["renderCloud"]) if data.get("renderCloud") else cloud
        if cloud and cloud.suffix.lower() not in (".lcc2", ".ply", ".spz"):
            raise ValueError("cloud must be an LCC2, PLY, or SPZ file")
        if data.get("renderCloud") and render_cloud.suffix.lower() != ".ply":
            raise ValueError("renderCloud must be a 3DGS PLY file")
        chunks = tuple(asset(name) for name in data.get("meshChunks", []))
        if not chunks and cloud is None and render_cloud is None:
            raise ValueError("Scene needs a cloud or mesh chunks")
        return cls(root, transform, chunks, cloud, render_cloud)


def _crop_faces(
    vertices: np.ndarray, faces: np.ndarray, points: np.ndarray, radius: float, above: float
) -> np.ndarray:
    starts = points[:-1]
    vectors = np.diff(points, axis=0)
    lengths = np.einsum("ij,ij->i", vectors, vectors)
    lengths[lengths == 0] = 1
    min_xyz = points.min(axis=0) - radius
    max_xyz = points.max(axis=0) + radius
    candidates = np.flatnonzero(((vertices >= min_xyz) & (vertices <= max_xyz)).all(axis=1))
    inside = np.zeros(len(vertices), dtype=bool)
    block_size = max(1, 200_000 // len(starts))
    for offset in range(0, len(candidates), block_size):
        indices = candidates[offset:offset + block_size]
        delta = vertices[indices, None] - starts
        along = np.clip(np.einsum("ijk,jk->ij", delta, vectors) / lengths, 0, 1)
        residual = delta - along[..., None] * vectors
        distance = np.einsum("ijk,ijk->ij", residual, residual)
        closest = distance.argmin(axis=1)
        row = np.arange(len(indices))
        inside[indices] = (distance[row, closest] <= radius**2) & (residual[row, closest, 2] <= above)
    return faces[inside[faces].all(axis=1)]


def _drop_specks(faces: np.ndarray, minimum: int) -> np.ndarray:
    if minimum <= 1 or not len(faces):
        return faces
    adjacent: dict[int, list[int]] = {}
    for face_id, face in enumerate(faces):
        for vertex in face:
            adjacent.setdefault(int(vertex), []).append(face_id)
    visited = np.zeros(len(faces), dtype=bool)
    keep = np.zeros_like(visited)
    for start in range(len(faces)):
        if visited[start]:
            continue
        component = [start]
        visited[start] = True
        for face_id in component:
            for vertex in faces[face_id]:
                for other in adjacent.pop(int(vertex), ()):
                    if not visited[other]:
                        visited[other] = True
                        component.append(other)
        if len(component) >= minimum:
            keep[component] = True
    return faces[keep]


def export_terrain(
    scene: SceneBundle,
    trajectory: dict,
    output: Path,
    *,
    radius: float,
    above: float,
    edge: float = 0,
    speck_min: int = 0,
) -> None:
    if not scene.mesh_chunks:
        raise ValueError("Scene has no mesh chunks")
    if not all(map(math.isfinite, (radius, above, edge))) or radius <= 0 or above < 0 or edge < 0 or speck_min < 0:
        raise ValueError("Radius must be positive and filter settings must be nonnegative")
    points = y_up_to_z_up(np.asarray([sample["T"] for sample in trajectory["samples"]], dtype=np.float64))
    vertices, faces = merge_chunks(list(scene.mesh_chunks), y_up=False, weld=0)
    rotation = quat_xyzw_to_matrix(np.asarray(scene.world_from_source[3:]))
    vertices = vertices @ rotation.T + scene.world_from_source[:3]
    faces = _crop_faces(vertices, faces, points, radius, above)
    vertices, faces = weld_vertices(vertices, faces, max(1e-4, edge))
    faces = _drop_specks(faces, speck_min)
    if not len(faces):
        raise ValueError("Terrain crop contains no triangles")
    used, inverse = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], inverse.reshape(faces.shape)
    output.mkdir(parents=True, exist_ok=True)
    write_triangle_ply(output / "terrain.ply", vertices, faces, "Z-up terrain in meters")
    write_metadata(output / "terrain.json", {
        "version": 1, "coordinateSystem": "z-up", "units": "meters", "up": [0, 0, 1],
        "origins": points.tolist(), "vertices": len(vertices), "triangles": len(faces),
        "radius": radius, "above": above, "edge": edge, "speckMin": speck_min,
    })


def terrain_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="gsrender terrain", description="Export Z-up terrain around a trajectory")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=3.0)
    parser.add_argument("--above", type=float, default=2.0)
    parser.add_argument("--edge", type=float, default=0.0)
    parser.add_argument("--speck-min", type=int, default=0)
    args = parser.parse_args(argv)
    export_terrain(
        SceneBundle.load(args.scene), load_trajectory(args.trajectory), args.out,
        radius=args.radius, above=args.above, edge=args.edge, speck_min=args.speck_min,
    )
    print(f"Exported {args.out / 'terrain.ply'} and {args.out / 'terrain.json'}")
    return 0
