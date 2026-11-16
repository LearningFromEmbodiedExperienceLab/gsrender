"""Which Gaussians a camera group keeps, and when that subset is rebuilt."""

from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from gsrender.grouping import GapGrouping, Grouping

def needs_recull(
    positions: np.ndarray,
    anchor: np.ndarray | None,
    slack: float,
    ended_now: bool,
) -> bool:
    """Recull on the first frame, after drifting past slack, or the step a camera first hits the path end."""
    if anchor is None or ended_now:
        return True
    return float(np.linalg.norm(positions - anchor, axis=1).max()) > slack


def gaussian_aabb(
    positions: np.ndarray, forwards: np.ndarray, view_radius: float, slack: float
) -> tuple[np.ndarray, np.ndarray]:
    look_ahead = positions + forwards * view_radius
    points = np.concatenate([positions, look_ahead], axis=0)
    pad = view_radius + slack
    return points.min(axis=0) - pad, points.max(axis=0) + pad


def capsule_ends(positions: np.ndarray, velocity: np.ndarray, slack: float) -> np.ndarray | None:
    """Far end of a slack-length segment along velocity. None when nothing is moving."""
    speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    if float(speed.max()) < 1e-4:
        return None
    direction = velocity / np.clip(speed, 1e-8, None)
    return positions + direction * slack


def off_capsule(positions: np.ndarray, anchor: np.ndarray, direction: np.ndarray, lateral: float) -> bool:
    delta = positions - anchor
    along = np.sum(delta * direction, axis=1, keepdims=True)
    perpendicular = np.linalg.norm(delta - along * direction, axis=1)
    return float(perpendicular.max()) > lateral


def heading_turned(forwards: np.ndarray, anchor_forwards: np.ndarray | None, degrees: float) -> bool:
    if anchor_forwards is None:
        return False
    dots = np.sum(forwards * anchor_forwards, axis=1)
    return float(dots.min()) < math.cos(math.radians(degrees))


def frustum_mask(means, views: np.ndarray, fov_deg: float, distance: float, pad_deg: float, indices=None):
    """Union of square-image pinhole wedges. Means stay if any camera can see them."""
    import torch

    selected = means if indices is None else means.index_select(0, indices)
    mask = torch.zeros(selected.shape[0], dtype=torch.bool, device=means.device)
    if selected.shape[0] == 0 or len(views) == 0:
        full = mask if indices is None else torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
        return full
    slope = math.tan(math.radians(fov_deg * 0.5 + pad_deg))
    ones = torch.ones(selected.shape[0], 1, device=means.device, dtype=means.dtype)
    homogeneous = torch.cat([selected, ones], dim=-1)
    views_t = torch.as_tensor(views, device=means.device, dtype=means.dtype)
    for view in views_t:
        camera = homogeneous @ view.T
        depth = camera[:, 2]
        limit = depth * slope
        mask |= (depth > 0.05) & (depth <= distance) & (camera[:, 0].abs() <= limit) & (camera[:, 1].abs() <= limit)
    if indices is None:
        return mask
    full = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    full[indices] = mask
    return full


class MeanGrid:
    """Occupied cells of Gaussian means. Built once; queries return indices inside an AABB."""

    def __init__(self, means, cell: float = 4.0):
        import torch

        self.means = means
        self.cell = float(cell)
        origin = means.amin(dim=0) - self.cell
        self.origin = origin
        ijk = torch.floor((means - origin) / self.cell).to(torch.int64)
        self.dims = ijk.amax(dim=0) + 1
        key = (ijk[:, 0] * self.dims[1] + ijk[:, 1]) * self.dims[2] + ijk[:, 2]
        order = torch.argsort(key)
        sorted_key = key[order]
        unique, counts = torch.unique_consecutive(sorted_key, return_counts=True)
        starts = torch.empty(unique.shape[0] + 1, dtype=torch.int64, device=means.device)
        starts[0] = 0
        starts[1:] = torch.cumsum(counts, 0)
        self.order = order
        self.keys = unique
        self.starts = starts

    def indices_in_aabb(self, lo: np.ndarray, hi: np.ndarray):
        import torch

        lo_t = torch.as_tensor(lo, device=self.means.device, dtype=self.means.dtype)
        hi_t = torch.as_tensor(hi, device=self.means.device, dtype=self.means.dtype)
        lo_i = torch.floor((lo_t - self.origin) / self.cell).to(torch.int64).clamp(min=0)
        hi_i = torch.minimum(torch.floor((hi_t - self.origin) / self.cell).to(torch.int64), self.dims - 1)
        if bool(torch.any(hi_i < lo_i)):
            return torch.empty(0, dtype=torch.int64, device=self.means.device)
        extent = hi_i - lo_i + 1
        if int(torch.prod(extent).item()) > 250_000:
            return None
        xs = torch.arange(int(lo_i[0]), int(hi_i[0]) + 1, device=self.means.device)
        ys = torch.arange(int(lo_i[1]), int(hi_i[1]) + 1, device=self.means.device)
        zs = torch.arange(int(lo_i[2]), int(hi_i[2]) + 1, device=self.means.device)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        query = (gx.reshape(-1) * self.dims[1] + gy.reshape(-1)) * self.dims[2] + gz.reshape(-1)
        found = torch.searchsorted(self.keys, query)
        valid = found < self.keys.shape[0]
        found = torch.where(valid, found, torch.zeros_like(found))
        valid = valid & (self.keys[found] == query)
        found = found[valid]
        if found.numel() == 0:
            return torch.empty(0, dtype=torch.int64, device=self.means.device)
        starts = self.starts[found]
        counts = self.starts[found + 1] - starts
        total = int(counts.sum().item())
        if total == 0:
            return torch.empty(0, dtype=torch.int64, device=self.means.device)
        run = torch.repeat_interleave(torch.arange(found.shape[0], device=self.means.device), counts)
        exclusive = torch.cumsum(counts, 0) - counts
        local = torch.arange(total, device=self.means.device) - torch.repeat_interleave(exclusive, counts)
        return self.order[starts[run] + local]


def wedge_aabb(views: np.ndarray, fov_deg: float, distance: float, pad_deg: float) -> tuple[np.ndarray, np.ndarray]:
    slope = math.tan(math.radians(fov_deg * 0.5 + pad_deg))
    points = []
    for view in views:
        camera = np.linalg.inv(np.asarray(view, dtype=np.float64))
        position = camera[:3, 3]
        right, up, forward = camera[:3, 0], camera[:3, 1], camera[:3, 2]
        far = position + forward * distance
        span = distance * slope
        points.append(position)
        for sign_x in (-1.0, 1.0):
            for sign_y in (-1.0, 1.0):
                points.append(far + right * (sign_x * span) + up * (sign_y * span))
    stacked = np.stack(points)
    return stacked.min(axis=0), stacked.max(axis=0)


def sphere_mask(means, centers: np.ndarray, radius: float):
    import torch

    mask = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    limit = radius * radius
    centers_t = torch.as_tensor(centers, device=means.device, dtype=means.dtype)
    for center in centers_t:
        mask |= torch.sum((means - center) ** 2, dim=-1) <= limit
    return mask


def capsule_mask(means, starts: np.ndarray, ends: np.ndarray, radius: float):
    import torch

    mask = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    limit = radius * radius
    starts_t = torch.as_tensor(starts, device=means.device, dtype=means.dtype)
    ends_t = torch.as_tensor(ends, device=means.device, dtype=means.dtype)
    for start, end in zip(starts_t, ends_t):
        segment = end - start
        denom = torch.dot(segment, segment).clamp(min=1e-12)
        along = torch.clamp(torch.sum((means - start) * segment, dim=-1) / denom, 0.0, 1.0)
        closest = start + along[:, None] * segment
        mask |= torch.sum((means - closest) ** 2, dim=-1) <= limit
    return mask


def frustum_xz(view: np.ndarray, fov_deg: float, distance: float) -> np.ndarray:
    """Top-down triangle of a square-image pinhole out to ``distance`` metres. Columns are X, Z."""
    camera = np.linalg.inv(view)
    position = camera[:3, 3]
    right = camera[:3, 0]
    forward = camera[:3, 2]
    half = distance * math.tan(math.radians(fov_deg) / 2.0)
    left = position + forward * distance - right * half
    right_point = position + forward * distance + right * half
    return np.stack([position, left, right_point])[:, [0, 2]]

class GaussianCull(Protocol):
    """Boolean mask of Gaussians visible to one camera group."""

    name: str
    view_radius: float
    slack: float

    def select(self, means, positions, forwards, velocity, views, grid, *, fov: float, frustum_pad: float, lateral: float):
        """Return ``(mask, travel direction or None)``."""


class AabbCull:
    name = "aabb"

    def __init__(self, view_radius: float, slack: float):
        self.view_radius = view_radius
        self.slack = slack

    def select(self, means, positions, forwards, velocity, views, grid, *, fov: float, frustum_pad: float, lateral: float):
        import torch

        del velocity, views, grid, fov, frustum_pad, lateral
        lo, hi = gaussian_aabb(positions, forwards, self.view_radius, self.slack)
        lo_t = torch.as_tensor(lo, device=means.device, dtype=means.dtype)
        hi_t = torch.as_tensor(hi, device=means.device, dtype=means.dtype)
        return ((means >= lo_t) & (means <= hi_t)).all(dim=-1), None


class SphereCull:
    name = "sphere"

    def __init__(self, view_radius: float, slack: float):
        self.view_radius = view_radius
        self.slack = slack

    def select(self, means, positions, forwards, velocity, views, grid, *, fov: float, frustum_pad: float, lateral: float):
        del forwards, velocity, views, grid, fov, frustum_pad, lateral
        return sphere_mask(means, positions, self.view_radius + self.slack), None


class CapsuleCull:
    """AABB on the first sample. Later samples follow a slack-length capsule along velocity."""

    name = "capsule"

    def __init__(self, view_radius: float, slack: float, lateral: float = 0.5):
        self.view_radius = view_radius
        self.slack = slack
        self.lateral = lateral

    def select(self, means, positions, forwards, velocity, views, grid, *, fov: float, frustum_pad: float, lateral: float):
        del views, grid, fov, frustum_pad
        if velocity is None:
            return AabbCull(self.view_radius, self.slack).select(
                means, positions, forwards, None, None, None, fov=fov, frustum_pad=frustum_pad, lateral=lateral
            )
        ends = capsule_ends(positions, velocity, self.slack)
        if ends is None:
            return sphere_mask(means, positions, self.view_radius + self.slack), None
        speed = np.linalg.norm(velocity, axis=1, keepdims=True)
        direction = velocity / np.clip(speed, 1e-8, None)
        return capsule_mask(means, positions, ends, self.view_radius + self.lateral), direction


class FrustumCull:
    """Pinhole wedge. Without camera matrices this falls back to the AABB."""

    name = "frustum"

    def __init__(self, view_radius: float, slack: float, fov: float = 65.0, pad_deg: float = 15.0):
        self.view_radius = view_radius
        self.slack = slack
        self.fov = fov
        self.pad_deg = pad_deg

    def select(self, means, positions, forwards, velocity, views, grid, *, fov: float, frustum_pad: float, lateral: float):
        del velocity, lateral
        if views is None:
            return AabbCull(self.view_radius, self.slack).select(
                means, positions, forwards, None, None, None, fov=fov, frustum_pad=frustum_pad, lateral=0.0
            )
        distance = self.view_radius + self.slack
        angle = self.fov if self.fov else fov
        pad = self.pad_deg if self.pad_deg else frustum_pad
        indices = None
        if grid is not None:
            lo, hi = wedge_aabb(views, angle, distance, pad)
            indices = grid.indices_in_aabb(lo - grid.cell, hi + grid.cell)
        return frustum_mask(means, views, angle, distance, pad, indices), None


def cull_strategy(name: str, view_radius: float, slack: float, lateral: float = 0.5, fov: float = 65.0, frustum_pad: float = 15.0) -> GaussianCull:
    if name == "aabb":
        return AabbCull(view_radius, slack)
    if name == "sphere":
        return SphereCull(view_radius, slack)
    if name == "capsule":
        return CapsuleCull(view_radius, slack, lateral)
    if name == "frustum":
        return FrustumCull(view_radius, slack, fov, frustum_pad)
    raise ValueError(f"unknown cull strategy {name!r}")


class HystereticCull:
    """Reuse one Gaussian subset until the pack leaves the slack ball around the anchor."""

    def __init__(self, scene, view_radius: float = 10.0, slack: float = 2.0, shape: str = "aabb", lateral: float = 0.5, strategy: GaussianCull | None = None):
        self.scene = scene
        self.means = scene.means
        self.strategy = strategy or cull_strategy(shape, view_radius, slack, lateral)
        self.view_radius = self.strategy.view_radius
        self.slack = self.strategy.slack
        self.shape = self.strategy.name
        self.lateral = getattr(self.strategy, "lateral", lateral)
        self.subset = None
        self.anchor: np.ndarray | None = None
        self.anchor_forwards: np.ndarray | None = None
        self.direction: np.ndarray | None = None
        self.previous: np.ndarray | None = None
        self.was_at_end = False
        self.reculls = 0
        self.subset_counts: list[int] = []
        self.fov = 65.0
        self.frustum_pad = 15.0
        self.grid = None

    def subset_for(self, positions: np.ndarray, forwards: np.ndarray, at_end: bool, views: np.ndarray | None = None):
        ended_now = at_end and not self.was_at_end
        sideways = (
            self.shape == "capsule"
            and self.anchor is not None
            and self.direction is not None
            and off_capsule(positions, self.anchor, self.direction, self.lateral)
        )
        turned = self.shape == "frustum" and heading_turned(forwards, self.anchor_forwards, self.frustum_pad)
        if needs_recull(positions, self.anchor, self.slack, ended_now) or sideways or turned:
            velocity = None if self.previous is None else positions - self.previous
            self._recull(positions, forwards, velocity, views)
        self.previous = positions.copy()
        self.was_at_end = at_end
        return self.subset

    def _recull(self, positions: np.ndarray, forwards: np.ndarray, velocity: np.ndarray | None, views: np.ndarray | None = None) -> None:
        mask, direction = self.strategy.select(
            self.means, positions, forwards, velocity, views, self.grid,
            fov=self.fov, frustum_pad=self.frustum_pad, lateral=self.lateral,
        )
        self.direction = direction
        if self.strategy.name == "frustum" and views is not None:
            self.anchor_forwards = forwards.copy()
        self.subset = self.scene[mask]
        self.anchor = positions.copy()
        self.reculls += 1
        self.subset_counts.append(int(mask.sum().item()))


class GroupedSpheres:
    """One Gaussian subset for each group. The subset shape is the cull strategy."""

    def __init__(
        self,
        scene,
        view_radius: float = 10.0,
        slack: float = 2.0,
        gap: float = 40.0,
        shape: str = "sphere",
        fov: float = 65.0,
        frustum_pad: float = 15.0,
        strategy: GaussianCull | None = None,
        grouping: Grouping | None = None,
    ):
        self.scene = scene
        self.means = scene.means
        self.strategy = strategy or cull_strategy(shape, view_radius, slack, fov=fov, frustum_pad=frustum_pad)
        self.grouping = grouping or GapGrouping(gap)
        self.view_radius = self.strategy.view_radius
        self.slack = self.strategy.slack
        self.gap = getattr(self.grouping, "gap", gap)
        self.shape = self.strategy.name
        self.fov = fov
        self.frustum_pad = frustum_pad
        self.grid = None
        self.anchor: np.ndarray | None = None
        self.anchor_forwards: np.ndarray | None = None
        self.groups: list[tuple[np.ndarray, object, int]] = []
        self.was_at_end = False
        self.reculls = 0
        self.work_counts: list[int] = []

    def prepare(self, positions: np.ndarray, at_end: bool, views: np.ndarray | None = None, forwards: np.ndarray | None = None):
        ended_now = at_end and not self.was_at_end
        moved = self.anchor is not None and float(np.linalg.norm(positions - self.anchor, axis=1).max()) > self.slack
        turned = self.strategy.name == "frustum" and forwards is not None and heading_turned(forwards, self.anchor_forwards, self.frustum_pad)
        if self.anchor is None or ended_now or moved or turned:
            self._rebuild(positions, views, forwards)
        self.was_at_end = at_end
        return self.groups

    def _rebuild(self, positions: np.ndarray, views: np.ndarray | None = None, forwards: np.ndarray | None = None) -> None:
        built = []
        work = 0
        for index in self.grouping.groups(positions):
            group_views = None if views is None else views[index]
            group_forwards = None if forwards is None else forwards[index]
            mask, _direction = self.strategy.select(
                self.means,
                positions[index],
                group_forwards,
                None,
                group_views,
                self.grid,
                fov=self.fov,
                frustum_pad=self.frustum_pad,
                lateral=getattr(self.strategy, "lateral", 0.5),
            )
            count = int(mask.sum().item())
            subset = self.scene[mask] if count else None
            built.append((index, subset, count))
            work += count
        self.groups = built
        self.anchor = positions.copy()
        self.anchor_forwards = None if forwards is None else forwards.copy()
        self.reculls += 1
        self.work_counts.append(work)

