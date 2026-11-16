"""Parse an XGRIDS LCC2 0.0.x index and collect per-LOD splat ranges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SplatRange:
    node_id: str
    lod: int
    file_index: int
    start: int
    count: int
    bound_min: tuple[float, float, float]
    bound_max: tuple[float, float, float]


@dataclass(frozen=True)
class Lcc2Index:
    path: Path
    root: Path
    version: str
    total_levels: int
    lod_splats: list[int]
    offset: tuple[float, float, float]
    splat_files: list[Path]
    environment_file: int | None
    ranges: list[SplatRange]


def _box(value: dict[str, Any]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    minimum = tuple(float(v) for v in value["min"])
    maximum = tuple(float(v) for v in value["max"])
    if len(minimum) != 3 or len(maximum) != 3:
        raise ValueError("LCC2 bounding box must have 3 components")
    return minimum, maximum  # type: ignore[return-value]


def _walk(node: dict[str, Any], depth: int, levels: int, out: list[SplatRange]) -> None:
    data = (node.get("data") or {}).get("3dgs")
    if depth > 0 and data:
        if depth > levels:
            raise ValueError("node depth exceeds totalLevels")
        start = int(data["start"])
        count = int(data["count"])
        if count:
            bound_min, bound_max = _box(node["boundingBox"])
            out.append(
                SplatRange(
                    node_id=str(node.get("id", "")),
                    lod=levels - depth,
                    file_index=int(data["name"]),
                    start=start,
                    count=count,
                    bound_min=bound_min,
                    bound_max=bound_max,
                )
            )
    children = node.get("child")
    if isinstance(children, dict):
        for child in children.values():
            _walk(child, depth + 1, levels, out)


def load_lcc2(path: Path) -> Lcc2Index:
    import json

    path = path.resolve()
    data = json.loads(path.read_text())
    version = data.get("version", "")
    if not isinstance(version, str) or not version.startswith("0.0."):
        raise ValueError(f"unsupported LCC2 version {version!r}")
    levels = int(data["totalLevels"])
    root = data["root"]
    files = [path.parent / name for name in root["splatFiles"]]
    if not files:
        raise ValueError("LCC2 has no splatFiles")
    env = (root.get("data") or {}).get("env")
    environment = int(env["name"]) if env is not None else None
    ranges: list[SplatRange] = []
    _walk(root, 0, levels, ranges)
    offset = tuple(float(v) for v in data.get("offset", (0, 0, 0)))
    return Lcc2Index(
        path=path,
        root=path.parent,
        version=version,
        total_levels=levels,
        lod_splats=[int(v) for v in data.get("lodSplats", [])],
        offset=offset,  # type: ignore[arg-type]
        splat_files=files,
        environment_file=environment,
        ranges=ranges,
    )


def ranges_for_lod(index: Lcc2Index, lod: int, *, include_environment: bool = False) -> list[SplatRange]:
    if lod < 0 or lod >= index.total_levels:
        raise ValueError(f"LOD must be 0..{index.total_levels - 1} (0 = finest)")
    selected = [item for item in index.ranges if item.lod == lod]
    if include_environment and index.environment_file is not None:
        selected.append(
            SplatRange(
                node_id="env",
                lod=-1,
                file_index=index.environment_file,
                start=0,
                count=-1,
                bound_min=(0.0, 0.0, 0.0),
                bound_max=(0.0, 0.0, 0.0),
            )
        )
    if not selected:
        raise ValueError(f"no splat nodes at LOD {lod}")
    return selected


def lod_summary(index: Lcc2Index) -> list[tuple[int, int, int]]:
    rows = []
    for lod in range(index.total_levels):
        items = [item for item in index.ranges if item.lod == lod]
        rows.append((lod, len(items), sum(item.count for item in items)))
    return rows
