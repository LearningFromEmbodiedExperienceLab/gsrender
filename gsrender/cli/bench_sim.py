"""Benchmark a camera pack stepping along a viewer trajectory.

The cloud stays on GPU. Grouping and culling are strategies on RenderPipeline.
``--backend gsplat`` or ``both`` runs the same pack through gsplat.rasterization().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from gsrender.cameras import load_trajectory, pinhole_matrix, poses_at_times
from gsrender.culling import cull_strategy
from gsrender.grouping import GapGrouping, PackPlacement, ScatteredPlacement, SingleGrouping
from gsrender.paths import DEFAULT_PLY, DEFAULT_TRAJ
from gsrender.pipeline import CameraPack, RenderPipeline, RenderSettings
from gsrender.render import GsplatScene, gaussians_to_fvdb, ply_gsplat_tensors, save_mp4
from gsrender.viz.topdown import write_topdown_html

SWEEP_COUNTS = (8, 16, 32, 64, 128)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, default=DEFAULT_PLY)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJ)
    parser.add_argument("-n", "--n-cameras", type=int, default=8)
    parser.add_argument("--sweep", action="store_true", help="try N = 8,16,32,64,128 and stop when cull OOMs")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--dt", type=float, default=0.1, help="trajectory seconds advanced per step")
    parser.add_argument("--pack-span", type=float, default=1.0, help="seconds of path separating a tight pack")
    parser.add_argument("--scattered", action="store_true", help="space cameras evenly over the whole path")
    parser.add_argument("--grouping", choices=("single", "gap"), default="single")
    parser.add_argument("--group-gap", type=float, default=40.0, help="metres from the group seed")
    parser.add_argument("--culling", choices=("none", "aabb", "sphere", "capsule", "frustum", "all"), default="aabb")
    parser.add_argument("--frustum-pad", type=float, default=15.0, help="extra degrees around the pinhole wedge")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=192)
    parser.add_argument("--view-radius", type=float, default=10.0)
    parser.add_argument("--slack", type=float, default=2.0)
    parser.add_argument("--lateral", type=float, default=0.5, help="capsule radius beyond the view radius")
    parser.add_argument("--min-radius-2d", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--no-grid", action="store_true", help="test every Gaussian in a frustum instead of the mean grid")
    parser.add_argument("--viz", type=Path, default=Path("decoded/sim-topdown.html"))
    parser.add_argument("--video", type=Path, default=None, help="mp4 of the first camera")
    parser.add_argument("--video-size", type=int, default=640)
    parser.add_argument("--no-compare", action="store_true", help="skip the full-cloud timing that the cull is compared against")
    parser.add_argument("--backend", choices=("fvdb", "gsplat", "both"), default="fvdb")
    return parser


def _placement(args):
    if args.scattered:
        return ScatteredPlacement()
    return PackPlacement(span=args.pack_span, seed=args.seed)


def _grouping(args):
    if args.grouping == "gap":
        return GapGrouping(args.group_gap)
    return SingleGrouping()


def _culling(args, name: str, fov: float):
    if name == "none":
        return None
    return cull_strategy(name, args.view_radius, args.slack, args.lateral, fov, args.frustum_pad)


def _print_row(row: dict) -> None:
    label = row.get("shape", "cull" if row["cull"] else "full")
    backend = f"{row.get('backend', 'fvdb'):<7}"
    subset = f"  subset {row['mean_subset_frac'] * 100:.2f}%  reculls {row['reculls']}" if row["cull"] else ""
    if row.get("groups"):
        subset += f"  groups {row['groups']:.1f}"
    e2e = row.get("e2e_mean_ms", row.get("e2e_ms", row["median_ms"]))
    cameras = row["cameras"]
    cam_fps = cameras * 1000.0 / e2e if e2e > 0 else 0.0
    print(
        f"{backend}  {label:<8}  N={cameras:<4}  chunk {row['chunk']:<4}  {row['gaussians']} gaussians  "
        f"render {row['median_ms']:.2f} ms  e2e mean {e2e:.2f} ms  {cam_fps:.0f} cam/s  "
        f"peak {row.get('peak_alloc_mb', 0):.0f} MiB{subset}"
    )


def _pipeline(scene, args, name: str, fov: float) -> RenderPipeline:
    return RenderPipeline(
        scene,
        grouping=_grouping(args),
        culling=_culling(args, name, fov),
        settings=RenderSettings(
            min_radius_2d=args.min_radius_2d, use_grid=not args.no_grid, backend=getattr(args, "backend_name", "fvdb")
        ),
    )


def _packs(trajectory: dict, offsets, args, *, steps: int, width: int, height: int):
    """Step the caller's offsets along the trajectory. The pipeline never sees this."""
    duration = float(trajectory["samples"][-1]["t"])
    near = float(trajectory["near"])
    far = float(trajectory["far"])
    projection = pinhole_matrix(width, height, float(trajectory["fov"]))
    time = 0.0
    for _step in range(args.warmup + steps):
        raw_times = time + offsets
        at_end = bool(np.any(raw_times >= duration))
        times = np.clip(raw_times, 0.0, duration)
        views, positions, forwards = poses_at_times(trajectory, times)
        yield CameraPack(views, positions, forwards, projection, width, height, near, far, at_end)
        time += args.dt


def _load_scene(ply: Path, backend: str):
    import torch

    if backend == "gsplat":
        print("gsplat rasterization()  (first call may JIT-compile CUDA)", file=sys.stderr)
        return GsplatScene(ply_gsplat_tensors(ply, torch.device("cuda")))
    return gaussians_to_fvdb(ply, torch.device("cuda"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.backend in ("gsplat", "both"):
        try:
            import gsplat  # noqa: F401
        except ImportError:
            raise SystemExit(
                f"gsplat is not installed for {sys.executable}. "
                "--backend gsplat needs it in this environment before the benchmark starts."
            )
    trajectory = load_trajectory(args.trajectory)
    fov = float(trajectory["fov"])
    duration = float(trajectory["samples"][-1]["t"])
    offsets, span = _placement(args).offsets(args.n_cameras, duration, args.steps, args.dt, args.warmup)
    print(f"camera span {span:.1f}s of {duration:.1f}s", file=sys.stderr)
    write_topdown_html(args.viz, trajectory, offsets, args.steps, args.dt, args.view_radius, args.slack)
    print(f"wrote {args.viz}")
    names = ("aabb", "sphere", "capsule", "frustum") if args.culling == "all" else (args.culling,)
    counts = SWEEP_COUNTS if args.sweep else (args.n_cameras,)
    backends = ("fvdb", "gsplat") if args.backend == "both" else (args.backend,)
    fvdb_ms: dict[tuple, float] = {}
    for backend in backends:
        args.backend_name = backend
        print(f"load {args.ply}  ({backend})", file=sys.stderr)
        scene = _load_scene(args.ply, backend)
        print(f"{scene.num_gaussians} gaussians  {backend}  {args.size}x{args.size}  clip {args.min_radius_2d}", file=sys.stderr)
        if args.video is not None and backend == backends[0]:
            video = _pipeline(scene, args, "none" if args.culling == "all" else args.culling, fov)
            frames = [
                video.render(pack)[0]
                for pack in _packs(
                    trajectory, offsets[:1], args, steps=args.steps, width=args.video_size, height=args.video_size
                )
            ][args.warmup:]
            save_mp4(np.stack(frames), args.video, 1.0 / args.dt if args.dt > 0 else 10.0)
            print(f"wrote {args.video}  {len(frames)} frames {args.video_size}x{args.video_size}")
        for count in counts:
            offsets, _span = _placement(args).offsets(count, duration, args.steps, args.dt, args.warmup)
            stop = False
            for name in names:
                row = _pipeline(scene, args, name, fov).run(
                    _packs(trajectory, offsets, args, steps=args.steps, width=args.size, height=args.size),
                    warmup=args.warmup,
                )
                if row is None:
                    print(f"{backend}  {name}  N={count}  does not fit", file=sys.stderr)
                    stop = args.culling != "all"
                    continue
                _print_row(row)
                key = (count, name)
                if backend == "fvdb":
                    fvdb_ms[key] = row["median_ms"]
                elif key in fvdb_ms and row["median_ms"] > 0:
                    print(f"      fvdb/gsplat {fvdb_ms[key] / row['median_ms']:.2f}×  (render median)")
                if not args.no_compare and name == args.culling and args.culling not in ("none", "all"):
                    full = _pipeline(scene, args, "none", fov).run(
                        _packs(trajectory, offsets, args, steps=args.steps, width=args.size, height=args.size),
                        warmup=args.warmup,
                    )
                    if full is None:
                        print(f"{backend}  full  N={count}  does not fit")
                    else:
                        _print_row(full)
                        if full["median_ms"] > 0:
                            print(f"      speedup {full['median_ms'] / row['median_ms']:.2f}× vs full cloud")
                        full_key = (count, "none")
                        if backend == "fvdb":
                            fvdb_ms[full_key] = full["median_ms"]
                        elif full_key in fvdb_ms and full["median_ms"] > 0:
                            print(f"      fvdb/gsplat {fvdb_ms[full_key] / full['median_ms']:.2f}×  (full cloud)")
            if stop:
                break
        del scene
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
