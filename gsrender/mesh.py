"""Merge XGRIDS LCC2 mesh chunks into one terrain mesh.

The chunks live in ``render2/data/mesh/*.ply`` (Z-up, meters, origin at the
LCC2 offset). The default export rotates them by −90° about X so they match
the scene-viewer and the decoded Gaussian PLYs (Y-up).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gsrender.paths import DEFAULT_LCC2, DEFAULT_MESH_DIR
FACE_DTYPE = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")], align=False)


def z_up_to_y_up(points: np.ndarray) -> np.ndarray:
    """(x, y, z) Z-up → (x, z, −y) Y-up. Same rotation as the scene-viewer."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    return np.column_stack([x, z, -y]).astype(np.float32, copy=False)


def y_up_to_z_up(points: np.ndarray) -> np.ndarray:
    """Inverse of ``z_up_to_y_up``."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    return np.column_stack([x, -z, y]).astype(np.float32, copy=False)


def read_triangle_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    marker = b"end_header\n"
    split = raw.find(marker)
    if split < 0:
        raise ValueError(f"{path} has no ASCII PLY header")
    header = raw[:split].decode("ascii")
    vertex_count = face_count = None
    for line in header.splitlines():
        if line.startswith("element vertex"):
            vertex_count = int(line.split()[-1])
        elif line.startswith("element face"):
            face_count = int(line.split()[-1])
        elif line.startswith("format ") and "binary_little_endian" not in line:
            raise ValueError(f"{path} is not binary little-endian PLY")
    if vertex_count is None or face_count is None:
        raise ValueError(f"{path} is missing vertex or face elements")
    body = memoryview(raw)[split + len(marker) :]
    vertex_bytes = vertex_count * 12
    vertices = np.frombuffer(body, dtype="<f4", count=vertex_count * 3, offset=0).reshape(vertex_count, 3).copy()
    face_bytes = body[vertex_bytes:]
    if len(face_bytes) != face_count * FACE_DTYPE.itemsize:
        raise ValueError(f"{path} faces are not packed triangles ({len(face_bytes)} bytes, {face_count} faces)")
    packed = np.frombuffer(face_bytes, dtype=FACE_DTYPE, count=face_count)
    if not np.all(packed["n"] == 3):
        raise ValueError(f"{path} contains a non-triangle face")
    faces = np.column_stack([packed["i0"], packed["i1"], packed["i2"]]).astype(np.int32, copy=False)
    return vertices, faces


def write_triangle_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, comment: str) -> None:
    if FACE_DTYPE.itemsize != 13:
        raise RuntimeError("face dtype is padded; refusing to write a misaligned PLY")
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment {comment}\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    packed = np.empty(len(faces), dtype=FACE_DTYPE)
    packed["n"] = 3
    packed["i0"] = faces[:, 0]
    packed["i1"] = faces[:, 1]
    packed["i2"] = faces[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(np.ascontiguousarray(vertices, dtype="<f4").tobytes())
        handle.write(packed.tobytes())


def write_binary_stl(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    triangles = vertices[faces].astype("<f4", copy=False)
    edges_u = triangles[:, 1] - triangles[:, 0]
    edges_v = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(edges_u, edges_v)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = (normals / np.clip(length, 1e-12, None)).astype("<f4")
    record = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v", "<f4", (3, 3)),
            ("attr", "<u2"),
        ],
        align=False,
    )
    packed = np.empty(len(faces), dtype=record)
    packed["normal"] = normals
    packed["v"] = triangles
    packed["attr"] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(b"terrain".ljust(80, b"\0"))
        handle.write(np.uint32(len(faces)).tobytes())
        handle.write(packed.tobytes())


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("# merged XGRIDS terrain\n")
        for x, y, z in vertices:
            handle.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        # OBJ is 1-based.
        shifted = faces.astype(np.int64) + 1
        for a, b, c in shifted:
            handle.write(f"f {a} {b} {c}\n")


def weld_vertices(vertices: np.ndarray, faces: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than ``tolerance`` meters and drop collapsed faces."""
    if tolerance > 0 and len(vertices):
        quant = np.round(vertices.astype(np.float64) / tolerance) * tolerance
        quant = np.ascontiguousarray(quant)
        keys = quant.view(np.dtype((np.void, quant.dtype.itemsize * vertices.shape[1]))).ravel()
        _unique, index, inverse = np.unique(keys, return_index=True, return_inverse=True)
        vertices = vertices[index]
        faces = inverse[faces]
    if len(faces):
        keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        faces = faces[keep]
    if not len(faces):
        empty_v = np.zeros((0, 3), dtype=np.float32)
        empty_f = np.zeros((0, 3), dtype=np.int32)
        return empty_v, empty_f
    used = np.unique(faces)
    if used.shape[0] != vertices.shape[0]:
        remap = np.empty(vertices.shape[0], dtype=np.int32)
        remap[used] = np.arange(used.shape[0], dtype=np.int32)
        vertices = vertices[used]
        faces = remap[faces]
    return np.ascontiguousarray(vertices, dtype=np.float32), np.ascontiguousarray(faces, dtype=np.int32)


def merge_chunks(paths: list[Path], *, y_up: bool, weld: float) -> tuple[np.ndarray, np.ndarray]:
    if not paths:
        raise ValueError("no mesh chunks")
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for path in paths:
        chunk_vertices, chunk_faces = read_triangle_ply(path)
        vertices.append(chunk_vertices)
        faces.append(chunk_faces + offset)
        offset += chunk_vertices.shape[0]
        print(f"  {path.name}  {chunk_vertices.shape[0]:,} verts  {chunk_faces.shape[0]:,} tris", file=sys.stderr)
    merged_vertices = np.concatenate(vertices, axis=0)
    merged_faces = np.concatenate(faces, axis=0)
    if y_up:
        merged_vertices = z_up_to_y_up(merged_vertices)
    return weld_vertices(merged_vertices, merged_faces, weld)


def load_georef(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    data = json.loads(path.read_text())
    return {
        "epsg": data.get("epsg"),
        "zUpOffset": [float(v) for v in data.get("offset", [])],
        "scale": [float(v) for v in data.get("scale", [])],
    }


def write_metadata(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR, help="directory of meshSplit PLY chunks")
    parser.add_argument("--lcc2", type=Path, default=DEFAULT_LCC2, help="index used for the UTM offset")
    parser.add_argument("--out", type=Path, default=Path("decoded/terrain.ply"), help="output mesh path")
    parser.add_argument("--format", choices=("ply", "stl", "obj"), default="ply")
    parser.add_argument("--z-up", action="store_true", help="keep native Z-up instead of the viewer's Y-up")
    parser.add_argument(
        "--weld",
        type=float,
        default=1e-4,
        help="merge vertices closer than this many meters; 0 keeps chunk duplicates",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = sorted(args.mesh_dir.glob("*.ply"))
    if not paths:
        raise SystemExit(f"no PLY chunks in {args.mesh_dir}")
    print(f"merge {len(paths)} chunks from {args.mesh_dir}", file=sys.stderr)
    vertices, faces = merge_chunks(paths, y_up=not args.z_up, weld=args.weld)
    frame = "Z-up" if args.z_up else "Y-up"
    comment = f"XGRIDS terrain {frame} meters"
    out = args.out
    if args.format == "stl" and out.suffix.lower() == ".ply":
        out = out.with_suffix(".stl")
    elif args.format == "obj" and out.suffix.lower() == ".ply":
        out = out.with_suffix(".obj")
    if args.format == "ply":
        write_triangle_ply(out, vertices, faces, comment)
    elif args.format == "stl":
        write_binary_stl(out, vertices, faces)
    else:
        write_obj(out, vertices, faces)
    bounds_min = vertices.min(axis=0).tolist()
    bounds_max = vertices.max(axis=0).tolist()
    meta = {
        "coordinateSystem": "z-up" if args.z_up else "y-up",
        "units": "meters",
        "vertices": int(vertices.shape[0]),
        "triangles": int(faces.shape[0]),
        "boundsMin": bounds_min,
        "boundsMax": bounds_max,
        "weldMeters": args.weld,
        "chunks": len(paths),
        "mesh": str(out),
        **load_georef(args.lcc2),
    }
    if not args.z_up:
        meta["zUpFromYUp"] = "x, -z, y"
        meta["utm"] = "z-up local + zUpOffset; z-up local is (x, -z, y) of this mesh"
    meta_path = out.with_suffix(".json")
    write_metadata(meta_path, meta)
    print(
        f"wrote {out}  {vertices.shape[0]:,} verts  {faces.shape[0]:,} tris  {frame}  "
        f"bounds {bounds_min} .. {bounds_max}"
    )
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
