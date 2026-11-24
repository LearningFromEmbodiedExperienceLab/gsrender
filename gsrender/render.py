"""Render a viewer camera trajectory with fvdb CUDA Gaussian splatting."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from gsrender.cameras import load_trajectory, pinhole_matrix, poses_for_video, sample_random_poses
from gsrender.paths import DEFAULT_LOD7, DEFAULT_TRAJ_DIR
from gsrender.ply import read_ply

DEFAULT_PLY = DEFAULT_LOD7
DEFAULT_TRAJ = DEFAULT_TRAJ_DIR
DEFAULT_BENCH_RADII = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def _latest_json(folder: Path) -> Path:
    files = sorted(folder.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no trajectory JSON in {folder}")
    return files[-1]


def _cuda_toolkit_version(home: Path) -> tuple[int, ...]:
    version_json = home / "version.json"
    if version_json.is_file():
        text = json.loads(version_json.read_text())["cuda"]["version"]
    else:
        version_txt = home / "version.txt"
        if not version_txt.is_file():
            return ()
        text = version_txt.read_text().strip().split()[-1]
    parts: list[int] = []
    for piece in text.split("."):
        digits = ""
        for char in piece:
            if not char.isdigit():
                break
            digits += char
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def prepare_gsplat_toolkit() -> None:
    """Point CUDA_HOME at a toolkit that can JIT gsplat.

    Torch falls back to ``/usr/local/cuda``. That tree is CUDA 11.7 here, and its
    nvcc rejects ``-std=c++20`` and ``sm_120``. gsplat needs both for an RTX 5090.
    CUDA 12.8 is the oldest toolkit with Blackwell.
    """
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    minimum = (12, 8)
    best: Path | None = None
    best_version: tuple[int, ...] = ()
    for home in Path("/usr/local").glob("cuda-*"):
        if not (home / "bin" / "nvcc").is_file():
            continue
        found = _cuda_toolkit_version(home)
        if found >= minimum and found > best_version:
            best, best_version = home, found
    if best is None:
        raise SystemExit(
            "gsplat needs nvcc from CUDA 12.8 or newer (C++20 and sm_120). "
            "/usr/local/cuda is too old, and no /usr/local/cuda-* toolkit qualifies. "
            "Install one or set CUDA_HOME."
        )
    os.environ["CUDA_HOME"] = str(best)
    print(f"gsplat nvcc from {best} (CUDA {'.'.join(str(part) for part in best_version)})", file=sys.stderr)


def ply_gsplat_tensors(ply: Path, device: torch.device) -> dict[str, torch.Tensor]:
    gaussians = read_ply(ply)
    xyzw = gaussians.quats_xyzw
    quats = torch.from_numpy(np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]))
    return {
        "means": torch.from_numpy(gaussians.means).to(device=device, dtype=torch.float32),
        "quats": torch.nn.functional.normalize(quats.to(device=device, dtype=torch.float32), dim=-1),
        "scales": torch.from_numpy(gaussians.scales).to(device=device, dtype=torch.float32),
        "opacities": torch.from_numpy(gaussians.opacities).to(device=device, dtype=torch.float32),
        "colors": torch.from_numpy(gaussians.sh_dc).to(device=device, dtype=torch.float32)[:, None, :],
    }


class GsplatScene:
    """Tensor cloud with the subset and render surface the simulation pipeline uses."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.means = tensors["means"]
        self.quats = tensors["quats"]
        self.scales = tensors["scales"]
        self.opacities = tensors["opacities"]
        self.colors = tensors["colors"]

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    def __getitem__(self, mask) -> "GsplatScene":
        return GsplatScene(
            {
                "means": self.means[mask],
                "quats": self.quats[mask],
                "scales": self.scales[mask],
                "opacities": self.opacities[mask],
                "colors": self.colors[mask],
            }
        )

    def render_images(
        self, world_to_camera, projection, width: int, height: int,
        near: float, far: float, sh_degree_to_use: int = 0,
        min_radius_2d: float = 0.0, *, mode: str = "RGB", tile_size: int = 16,
    ):
        prepare_gsplat_toolkit()
        from gsplat import rasterization

        channels = {"RGB": 3, "ED": 1, "RGB+ED": 4}[mode]
        if self.num_gaussians == 0 or world_to_camera.shape[0] == 0:
            shape = (world_to_camera.shape[0], height, width)
            return world_to_camera.new_zeros((*shape, channels)), world_to_camera.new_zeros((*shape, 1))
        # gsplat 1.5.x validates this argument even in depth-only mode.
        depth_only = mode == "ED"
        return rasterization(
            self.means,
            self.quats,
            self.scales,
            self.opacities,
            self.opacities[:, None] if depth_only else self.colors,
            world_to_camera,
            projection,
            width,
            height,
            near_plane=near,
            far_plane=far,
            radius_clip=min_radius_2d,
            sh_degree=None if depth_only else max(sh_degree_to_use, 0),
            packed=True,
            render_mode=mode,
            tile_size=tile_size,
        )[:2]


def _gaussian_splat_cls():
    try:
        from fvdb import GaussianSplat3d  # fvdb-core 0.5.x
    except ImportError:
        from fvdb_reality_capture import GaussianSplat3d  # 0.6+ moved the class here
    return GaussianSplat3d


def _fvdb_version() -> str:
    try:
        import fvdb
        return str(getattr(fvdb, "__version__", "?"))
    except Exception:
        return "?"


def gaussians_to_fvdb(ply: Path, device: torch.device):
    GaussianSplat3d = _gaussian_splat_cls()

    try:
        splats, _meta = GaussianSplat3d.from_ply(ply, device=str(device))
        return splats
    except TypeError:
        pass
    gaussians = read_ply(ply)
    means = torch.from_numpy(gaussians.means).to(device=device, dtype=torch.float32)
    xyzw = gaussians.quats_xyzw
    quats = torch.from_numpy(np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]])).to(
        device=device, dtype=torch.float32
    )
    log_scales = torch.from_numpy(np.log(np.clip(gaussians.scales, 1e-12, None))).to(device=device, dtype=torch.float32)
    clipped = np.clip(gaussians.opacities, 1e-6, 1 - 1e-6)
    logit = torch.from_numpy(np.log(clipped / (1 - clipped))).to(device=device, dtype=torch.float32)
    sh0 = torch.from_numpy(gaussians.sh_dc).to(device=device, dtype=torch.float32)[:, None, :]
    shn = torch.zeros(means.shape[0], 0, 3, device=device, dtype=torch.float32)
    return GaussianSplat3d.from_tensors(means, quats, log_scales, logit, sh0, shn, detach=True)


def save_mp4(frames: np.ndarray, path: Path, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        directory = path.with_suffix("")
        directory.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        for index, frame in enumerate(frames):
            Image.fromarray(frame).save(directory / f"{index:05d}.png")
        print(f"ffmpeg not found; wrote PNG frames under {directory}", file=sys.stderr)
        return
    height, width = frames.shape[1:3]
    process = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _, err = process.communicate(input=frames.tobytes())
    if process.returncode:
        raise RuntimeError(err.decode("utf-8", errors="replace")[-2000:])


def _camera_tensors(views: np.ndarray, k: np.ndarray):
    k_t = torch.from_numpy(np.broadcast_to(k, (views.shape[0], 3, 3)).copy()).to(device="cuda", dtype=torch.float32)
    w2c = torch.from_numpy(views).to(device="cuda", dtype=torch.float32)
    return w2c, k_t


def render_images_cuda(splats, w2c, k_t, width: int, height: int, near: float, far: float, min_radius_2d: float):
    return splats.render_images(
        w2c, k_t, width, height, near, far, sh_degree_to_use=0, min_radius_2d=min_radius_2d
    )


def render_batches(
    splats, views: np.ndarray, k: np.ndarray, width: int, height: int, near: float, far: float, batch: int, min_radius_2d: float
):
    images = []
    w2c, k_t = _camera_tensors(views, k)
    for start in range(0, views.shape[0], batch):
        stop = min(start + batch, views.shape[0])
        rgb, _alpha = render_images_cuda(
            splats, w2c[start:stop], k_t[start:stop], width, height, near, far, min_radius_2d
        )
        chunk = rgb.detach().float().clamp(0, 1)[..., :3].cpu().numpy()
        images.append((chunk * 255.0 + 0.5).astype(np.uint8))
        print(f"rendered {stop}/{views.shape[0]}", file=sys.stderr)
    return np.concatenate(images, axis=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, default=DEFAULT_PLY, help="decoded 3DGS PLY (Y-up)")
    parser.add_argument("--trajectory", type=Path, default=None, help="viewer camera-trajectory JSON")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--speed", type=float, default=1.0, help="path time multiplier; 1 is realtime")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--batch", type=int, default=1, help="cameras per CUDA call")
    parser.add_argument("--out", type=Path, default=Path("decoded/fvdb-trajectory.mp4"))
    parser.add_argument("--bench", action="store_true", help="time a single batched render of N random cameras")
    parser.add_argument("-n", "--n-cameras", type=int, default=64, help="random cameras along the trajectory (bench)")
    parser.add_argument("--bench-size", type=int, default=192, help="square resolution for --bench")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--min-radius-2d",
        type=float,
        nargs="+",
        default=None,
        help="drop Gaussians whose projected radius is below this (pixels). Several values sweep in --bench",
    )
    parser.add_argument(
        "--backend",
        choices=("fvdb", "gsplat", "both"),
        default="fvdb",
        help="bench renderer; gsplat uses rasterization() (PyPI 1.5.3, not HiGS)",
    )
    return parser


def _cuda_median_ms(render_fn, warmup: int, repeats: int) -> tuple[float, object]:
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    result = None
    for _ in range(max(0, warmup)):
        result = render_fn()
        torch.cuda.synchronize()
    times = []
    for _ in range(max(1, repeats)):
        starter.record()
        result = render_fn()
        ender.record()
        ender.synchronize()
        times.append(starter.elapsed_time(ender))
    return float(np.median(np.array(times, dtype=np.float64))), result


def bench_batch(
    splats,
    views: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
    near: float,
    far: float,
    warmup: int,
    repeats: int,
    min_radius_2d: float,
) -> dict:
    w2c, k_t = _camera_tensors(views, k)

    def render():
        return render_images_cuda(splats, w2c, k_t, width, height, near, far, min_radius_2d)

    median_ms, result = _cuda_median_ms(render, warmup, repeats)
    rgb, alpha = result
    return _bench_stats(f"fvdb-{_fvdb_version()}", min_radius_2d, views.shape[0], width, height, repeats, median_ms, alpha)


def bench_gsplat(
    tensors: dict[str, torch.Tensor],
    views: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
    near: float,
    far: float,
    warmup: int,
    repeats: int,
    radius_clip: float,
) -> dict:
    prepare_gsplat_toolkit()
    from gsplat import rasterization

    w2c, k_t = _camera_tensors(views, k)

    def render():
        with torch.no_grad():
            rgb, alpha, _meta = rasterization(
                tensors["means"],
                tensors["quats"],
                tensors["scales"],
                tensors["opacities"],
                tensors["colors"],
                w2c,
                k_t,
                width,
                height,
                near_plane=near,
                far_plane=far,
                radius_clip=radius_clip,
                sh_degree=0,
                packed=True,
                render_mode="RGB",
            )
        return rgb, alpha

    median_ms, result = _cuda_median_ms(render, warmup, repeats)
    rgb, alpha = result
    return _bench_stats("gsplat", radius_clip, views.shape[0], width, height, repeats, median_ms, alpha)


def _bench_stats(backend: str, radius: float, cameras: int, width: int, height: int, repeats: int, median_ms: float, alpha) -> dict:
    median_s = median_ms / 1000.0
    return {
        "backend": backend,
        "min_radius_2d": radius,
        "cameras": cameras,
        "width": width,
        "height": height,
        "repeats": repeats,
        "median_s": median_s,
        "fps": cameras / median_s,
        "ms_per_camera": median_ms / cameras,
        "mean_alpha": float(alpha.float().mean().item()),
    }


def _print_bench_row(stats: dict, n_gaussians: int, baseline_ms: float | None) -> None:
    median_ms = stats["median_s"] * 1000.0
    speedup = "" if baseline_ms is None or median_ms <= 0 else f"  {baseline_ms / median_ms:.2f}×"
    print(
        f"{stats['backend']:<16}  min_radius_2d={stats['min_radius_2d']:<5g}  {n_gaussians} gaussians  "
        f"{stats['cameras']} cam  {stats['width']}x{stats['height']}  "
        f"median {median_ms:.2f} ms  ({stats['fps']:.1f} cam/s, {stats['ms_per_camera']:.3f} ms/cam)  "
        f"mean_alpha {stats['mean_alpha']:.3f}{speedup}"
    )



def render_images(
    splats, w2c, k_t, width: int, height: int, near: float, far: float, min_radius_2d: float, batch_state: list[int]
) -> int:
    """Render every camera. Returns the chunk size that fit. Drops images on device."""
    cameras = int(w2c.shape[0])
    batch = min(batch_state[0], cameras)
    while True:
        try:
            with torch.inference_mode():
                for start in range(0, cameras, batch):
                    rgb, alpha = splats.render_images(
                        w2c[start:batch + start],
                        k_t[start:batch + start],
                        width,
                        height,
                        near,
                        far,
                        sh_degree_to_use=0,
                        min_radius_2d=min_radius_2d,
                    )
                    del rgb, alpha
            batch_state[0] = batch
            return batch
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            print(f"OOM at {cameras} cameras; chunking by {batch}", file=sys.stderr)
