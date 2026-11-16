"""Render a viewer trajectory, or benchmark one batched render."""

from __future__ import annotations

import sys

import numpy as np
import torch

from gsrender.cameras import load_trajectory, pinhole_matrix, poses_for_video, sample_random_poses
from gsrender.render import (
    DEFAULT_BENCH_RADII,
    _latest_json,
    _print_bench_row,
    bench_batch,
    bench_gsplat,
    build_parser,
    gaussians_to_fvdb,
    ply_gsplat_tensors,
    render_batches,
    save_mp4,
)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for fvdb rendering")
    from gsrender.paths import DEFAULT_TRAJ_DIR

    traj_path = args.trajectory or _latest_json(DEFAULT_TRAJ_DIR)
    trajectory = load_trajectory(traj_path)
    fov = float(trajectory["fov"])
    near = float(trajectory["near"])
    far = float(trajectory["far"])
    print(f"load {args.ply}  ({traj_path.name})", file=sys.stderr)
    backends = ("fvdb", "gsplat") if args.backend == "both" else (args.backend,)
    if args.bench:
        size = max(1, args.bench_size)
        views, _times = sample_random_poses(trajectory, max(1, args.n_cameras), np.random.default_rng(args.seed))
        k = pinhole_matrix(size, size, fov)
        radii = args.min_radius_2d if args.min_radius_2d is not None else list(DEFAULT_BENCH_RADII)
        n_gaussians = None
        for backend in backends:
            baseline_ms = None
            if backend == "fvdb":
                splats = gaussians_to_fvdb(args.ply, torch.device("cuda"))
                n_gaussians = int(splats.means.shape[0])
                for radius in radii:
                    stats = bench_batch(splats, views, k, size, size, near, far, args.warmup, args.repeats, radius)
                    if baseline_ms is None:
                        baseline_ms = stats["median_s"] * 1000.0
                    _print_bench_row(stats, n_gaussians, baseline_ms)
                del splats
            else:
                tensors = ply_gsplat_tensors(args.ply, torch.device("cuda"))
                n_gaussians = int(tensors["means"].shape[0])
                print("gsplat rasterization()  (first call may JIT-compile CUDA)", file=sys.stderr)
                for radius in radii:
                    stats = bench_gsplat(tensors, views, k, size, size, near, far, args.warmup, args.repeats, radius)
                    if baseline_ms is None:
                        baseline_ms = stats["median_s"] * 1000.0
                    _print_bench_row(stats, n_gaussians, baseline_ms)
                del tensors
            torch.cuda.empty_cache()
        return 0
    splats = gaussians_to_fvdb(args.ply, torch.device("cuda"))
    n_gaussians = int(splats.means.shape[0])
    min_radius_2d = 0.0 if args.min_radius_2d is None else args.min_radius_2d[0]
    views, _times = poses_for_video(trajectory, args.fps, args.speed)
    k = pinhole_matrix(args.width, args.height, fov)
    print(f"{views.shape[0]} frames @ {args.fps} fps ×{args.speed}  {n_gaussians} gaussians", file=sys.stderr)
    frames = render_batches(splats, views, k, args.width, args.height, near, far, max(1, args.batch), min_radius_2d)
    save_mp4(frames, args.out, args.fps)
    print(f"wrote {args.out}  {frames.shape[0]} frames {args.width}x{args.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
