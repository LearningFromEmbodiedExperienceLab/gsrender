"""Decode an LCC2 SOG scene at one LOD into a SuperSplat 3DGS PLY."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gsrender.lcc2 import Lcc2Index, load_lcc2, lod_summary, ranges_for_lod
from gsrender.ply import write_ply
from gsrender.sog import Gaussians, concat_gaussians, decode_sog, rotate_z_up_to_y_up, slice_gaussians

from gsrender.paths import DEFAULT_LCC2


def decode_lod(
    index: Lcc2Index,
    lod: int,
    *,
    include_environment: bool = False,
    y_up: bool = True,
) -> Gaussians:
    selected = ranges_for_lod(index, lod, include_environment=include_environment)
    cache: dict[int, Gaussians] = {}
    parts: list[Gaussians] = []
    for item in selected:
        if item.file_index not in cache:
            path = index.splat_files[item.file_index]
            print(f"decode {path.name} ({item.file_index})", file=sys.stderr)
            cache[item.file_index] = decode_sog(path)
        decoded = cache[item.file_index]
        start = 0 if item.count < 0 else item.start
        count = decoded.means.shape[0] if item.count < 0 else item.count
        parts.append(slice_gaussians(decoded, start, count))
    gaussians = concat_gaussians(parts)
    if y_up:
        gaussians = rotate_z_up_to_y_up(gaussians)
    return gaussians


def print_lods(index: Lcc2Index) -> None:
    print(f"{index.path}")
    print(f"version {index.version}  levels {index.total_levels}  offset {index.offset}")
    print(f"{'LOD':>4}  {'meaning':<10}  {'nodes':>6}  {'splats':>12}  {'index lodSplats':>16}")
    for lod, nodes, splats in lod_summary(index):
        label = "finest" if lod == 0 else ("coarsest" if lod == index.total_levels - 1 else "")
        listed = index.lod_splats[lod] if lod < len(index.lod_splats) else ""
        print(f"{lod:4d}  {label:<10}  {nodes:6d}  {splats:12,d}  {listed!s:>16}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcc2", type=Path, default=DEFAULT_LCC2, help="path to the .lcc2 index")
    parser.add_argument("--lod", type=int, default=None, help="LOD to export; 0 is finest, highest is coarsest")
    parser.add_argument("--out", type=Path, default=None, help="output .ply path")
    parser.add_argument("--list", action="store_true", help="print LOD sizes and exit")
    parser.add_argument("--environment", action="store_true", help="append the environment SOG")
    parser.add_argument("--z-up", action="store_true", help="keep native Z-up instead of the viewer's Y-up")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    index = load_lcc2(args.lcc2)
    if args.list or args.lod is None:
        print_lods(index)
        if args.list:
            return 0
        print("pass --lod N to write a PLY (start with the coarsest LOD for SuperSplat)", file=sys.stderr)
        return 2
    gaussians = decode_lod(index, args.lod, include_environment=args.environment, y_up=not args.z_up)
    out = args.out or Path("decoded") / f"{args.lcc2.stem}-lod{args.lod}.ply"
    write_ply(out, gaussians)
    frame = "Z-up" if args.z_up else "Y-up"
    print(f"wrote {out}  ({gaussians.means.shape[0]:,} gaussians, {frame})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
