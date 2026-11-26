"""Viewer trajectory JSON → fvdb batched pinhole cameras."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def load_trajectory(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get("coordinateSystem") != "y-up":
        raise ValueError("Expected viewer trajectory coordinateSystem y-up")
    samples = data.get("samples") or []
    if len(samples) < 2:
        raise ValueError("Trajectory needs at least two samples")
    times = np.asarray([sample["t"] for sample in samples], dtype=float)
    positions = np.asarray([sample["T"] for sample in samples], dtype=float)
    rotations = np.asarray([sample["R"] for sample in samples], dtype=float)
    if (
        not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0)
        or positions.shape != (len(samples), 3) or not np.isfinite(positions).all()
        or rotations.shape != (len(samples), 4)
        or not np.allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid camera trajectory samples")
    return data


def video_frame_count(duration: float, fps: float, speed: float) -> int:
    if duration < 0 or fps <= 0 or speed <= 0:
        raise ValueError("Invalid video timing")
    return max(1, round(duration * fps / speed))


def trajectory_time_at_frame(index: int, fps: float, speed: float, duration: float) -> float:
    return min(duration, max(0.0, index * speed / fps))


def interpolate_pose(samples: list[dict], t: float) -> tuple[np.ndarray, np.ndarray]:
    times = [float(sample["t"]) for sample in samples]
    if t <= times[0] or len(samples) == 1:
        sample = samples[0]
        return np.array(sample["T"], dtype=np.float64), np.array(sample["R"], dtype=np.float64)
    if t >= times[-1]:
        sample = samples[-1]
        return np.array(sample["T"], dtype=np.float64), np.array(sample["R"], dtype=np.float64)
    lo, hi = 0, len(samples) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid
        else:
            hi = mid
    a, b = samples[lo], samples[hi]
    span = times[hi] - times[lo]
    u = 0.0 if span <= 0 else (t - times[lo]) / span
    position = (1.0 - u) * np.array(a["T"], dtype=np.float64) + u * np.array(b["T"], dtype=np.float64)
    return position, _slerp(np.array(a["R"], dtype=np.float64), np.array(b["R"], dtype=np.float64), u)


def _slerp(qa: np.ndarray, qb: np.ndarray, u: float) -> np.ndarray:
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    dot = float(np.clip(np.dot(qa, qb), -1.0, 1.0))
    if dot < 0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        out = qa + u * (qb - qa)
        return out / np.linalg.norm(out)
    theta = math.acos(dot)
    return (math.sin((1.0 - u) * theta) * qa + math.sin(u * theta) * qb) / math.sin(theta)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def camera_to_world(position: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_xyzw_to_matrix(quat_xyzw)
    matrix[:3, 3] = position
    return matrix


def world_to_camera_cv(camera_to_world_gl: np.ndarray) -> np.ndarray:
    return GL_TO_CV @ np.linalg.inv(camera_to_world_gl)


def pinhole_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    fy = 0.5 * height / math.tan(math.radians(fov_deg) / 2.0)
    fx = fy
    return np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)


def poses_for_video(trajectory: dict, fps: float, speed: float) -> tuple[np.ndarray, list[float]]:
    samples = trajectory["samples"]
    duration = float(samples[-1]["t"])
    count = video_frame_count(duration, fps, speed)
    times = [trajectory_time_at_frame(index, fps, speed, duration) for index in range(count)]
    matrices = np.stack(
        [world_to_camera_cv(camera_to_world(*interpolate_pose(samples, time))) for time in times]
    )
    return matrices.astype(np.float32), times


def sample_random_poses(trajectory: dict, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if count < 1:
        raise ValueError("Need at least one camera")
    samples = trajectory["samples"]
    duration = float(samples[-1]["t"])
    times = rng.uniform(0.0, duration, size=count)
    matrices = np.stack(
        [world_to_camera_cv(camera_to_world(*interpolate_pose(samples, float(time)))) for time in times]
    )
    return matrices.astype(np.float32), times.astype(np.float64)

def opengl_forward(world_to_camera: np.ndarray) -> np.ndarray:
    """OpenCV +Z of this view, in world coordinates. That is the direction the camera looks."""
    return np.linalg.inv(world_to_camera)[:3, 2]


def poses_at_times(trajectory: dict, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    samples = trajectory["samples"]
    views = []
    positions = []
    forwards = []
    for time in times:
        position, quat = interpolate_pose(samples, float(time))
        view = world_to_camera_cv(camera_to_world(position, quat))
        views.append(view)
        positions.append(position)
        forwards.append(opengl_forward(view))
    return (
        np.stack(views).astype(np.float32),
        np.stack(positions).astype(np.float64),
        np.stack(forwards).astype(np.float64),
    )
