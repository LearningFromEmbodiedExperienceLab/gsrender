"""Render the camera packs a caller supplies, with a grouping and a cull strategy.

The caller decides where the cameras are and how they move. This pipeline only
groups those cameras, culls Gaussians, and renders.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

import numpy as np

from gsrender.culling import (
    FrustumCull,
    GaussianCull,
    GroupedSpheres,
    HystereticCull,
    MeanGrid,
)
from gsrender.grouping import GapGrouping, Grouping, SingleGrouping
from gsrender.render import _camera_tensors, render_images


@dataclass
class CameraPack:
    """Cameras to render at one instant.

    ``views`` is ``(N, 4, 4)`` world-to-camera. ``positions`` and ``forwards`` are
    world-space ``(N, 3)``. ``projection`` is ``(3, 3)`` or ``(N, 3, 3)``.
    """

    views: np.ndarray
    positions: np.ndarray
    forwards: np.ndarray
    projection: np.ndarray
    width: int
    height: int
    near: float
    far: float
    at_end: bool = False


@dataclass
class RenderSettings:
    min_radius_2d: float = 2.0
    use_grid: bool = True
    backend: str = "fvdb"


class RenderPipeline:
    """Group and cull a scene, then render each camera pack it is given.

    ``grouping`` splits one pack into batches that share a Gaussian subset.
    ``culling`` chooses which Gaussians each batch keeps. ``None`` keeps the full cloud.
    A single group reuses its subset until the cameras leave the slack region.
    :class:`GapGrouping` rebuilds one subset per group. Cull state persists across packs.
    """

    def __init__(
        self,
        scene,
        grouping: Grouping | None = None,
        culling: GaussianCull | None = None,
        settings: RenderSettings | None = None,
    ):
        self.scene = scene
        self.grouping = grouping or SingleGrouping()
        self.culling = culling
        self.settings = settings or RenderSettings()
        self._pack: HystereticCull | None = None
        self._groups: GroupedSpheres | None = None
        self._bound = False

    def _bind(self) -> None:
        if self._bound or self.scene is None:
            return
        fov = getattr(self.culling, "fov", 65.0)
        pad = getattr(self.culling, "pad_deg", 15.0)
        grid = None
        if self.settings.use_grid and isinstance(self.culling, FrustumCull):
            grid = MeanGrid(self.scene.means)
        if self.culling is None:
            self._pack = None
            self._groups = None
        elif isinstance(self.grouping, GapGrouping):
            self._groups = GroupedSpheres(
                self.scene, strategy=self.culling, grouping=self.grouping, fov=fov, frustum_pad=pad
            )
            self._groups.grid = grid
        else:
            self._pack = HystereticCull(self.scene, strategy=self.culling)
            self._pack.fov = fov
            self._pack.frustum_pad = pad
            self._pack.grid = grid
        self._bound = True

    def render(self, pack: CameraPack) -> np.ndarray:
        """Render ``pack`` and return ``(N, H, W, 3)`` uint8 RGB. Updates the cull."""
        import torch

        self._bind()
        splats, groups = self._prepare(pack)
        projection = self._projection(pack)
        images = np.zeros((pack.views.shape[0], pack.height, pack.width, 3), dtype=np.uint8)
        with torch.inference_mode():
            if groups is None:
                w2c, k_t = _camera_tensors(pack.views, projection)
                rgb, _alpha = splats.render_images(
                    w2c, k_t, pack.width, pack.height, pack.near, pack.far,
                    sh_degree_to_use=0, min_radius_2d=self.settings.min_radius_2d,
                )
                images[:] = (rgb.detach().float().clamp(0, 1)[..., :3].cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            else:
                for index, subset, count in groups:
                    if subset is None or count == 0:
                        continue
                    w2c, k_t = _camera_tensors(pack.views[index], self._rows(projection, index))
                    rgb, _alpha = subset.render_images(
                        w2c, k_t, pack.width, pack.height, pack.near, pack.far,
                        sh_degree_to_use=0, min_radius_2d=self.settings.min_radius_2d,
                    )
                    images[index] = (rgb.detach().float().clamp(0, 1)[..., :3].cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        return images

    def run(self, packs: Iterable[CameraPack], *, warmup: int = 0) -> dict | None:
        """Time every pack after ``warmup``. Images stay on device and are discarded."""
        import torch

        self._bind()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        total = int(self.scene.num_gaussians)
        render_ms = []
        e2e_ms = []
        subset_fracs = []
        group_counts = []
        recull_mark = 0
        cameras = 0
        chunk = 1
        batch_state: list[int] | None = None
        grouped = self._groups is not None
        try:
            for step, pack in enumerate(packs):
                cameras = int(pack.views.shape[0])
                if batch_state is None:
                    batch_state = [cameras]
                torch.cuda.synchronize()
                started = perf_counter()
                splats, active_groups = self._prepare(pack)
                projection = self._projection(pack)
                held: dict[str, int] = {}

                def draw(splats=splats, pack=pack, projection=projection, held=held, active_groups=active_groups):
                    if active_groups is None:
                        w2c, k_t = _camera_tensors(pack.views, projection)
                        held["chunk"] = render_images(
                            splats, w2c, k_t, pack.width, pack.height, pack.near, pack.far,
                            self.settings.min_radius_2d, batch_state,
                        )
                        return
                    held["chunk"] = 0
                    for index, subset, count in active_groups:
                        if subset is None or count == 0:
                            continue
                        w2c, k_t = _camera_tensors(pack.views[index], self._rows(projection, index))
                        state = [int(index.shape[0])]
                        held["chunk"] = max(
                            held["chunk"],
                            render_images(
                                subset, w2c, k_t, pack.width, pack.height, pack.near, pack.far,
                                self.settings.min_radius_2d, state,
                            ),
                        )

                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)
                starter.record()
                draw()
                ender.record()
                ender.synchronize()
                if step < warmup:
                    recull_mark = self._groups.reculls if self._groups is not None else (0 if self._pack is None else self._pack.reculls)
                else:
                    if self._groups is not None:
                        subset_fracs.append(self._groups.work_counts[-1] / total)
                        group_counts.append(len(self._groups.groups))
                    elif self._pack is not None:
                        subset_fracs.append(self._pack.subset_counts[-1] / total)
                    e2e_ms.append((perf_counter() - started) * 1000.0)
                    render_ms.append(starter.elapsed_time(ender))
                chunk = held["chunk"]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return None
        if not render_ms:
            raise ValueError("No measured packs; warmup consumed the sequence")
        times_ms = np.asarray(render_ms, dtype=np.float64)
        totals = np.asarray(e2e_ms, dtype=np.float64)
        shape = "full" if self.culling is None else ("groups" if grouped else self.culling.name)
        return {
            "cull": self.culling is not None,
            "shape": shape,
            "groups": 0.0 if not group_counts else float(np.mean(group_counts)),
            "cameras": cameras,
            "median_ms": float(np.median(times_ms)),
            "mean_ms": float(times_ms.mean()),
            "e2e_ms": float(np.median(totals)),
            "e2e_mean_ms": float(totals.mean()),
            "reculls": (self._groups.reculls if self._groups is not None else (0 if self._pack is None else self._pack.reculls)) - recull_mark,
            "mean_subset_frac": float(np.mean(subset_fracs)) if subset_fracs else 1.0,
            "chunk": int(chunk),
            "gaussians": total,
            "backend": self.settings.backend,
            "peak_alloc_mb": torch.cuda.max_memory_allocated() / (1024 ** 2),
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / (1024 ** 2),
        }

    def _prepare(self, pack: CameraPack):
        if self._groups is not None:
            return self.scene, self._groups.prepare(pack.positions, pack.at_end, pack.views, pack.forwards)
        if self._pack is not None:
            return self._pack.subset_for(pack.positions, pack.forwards, pack.at_end, pack.views), None
        return self.scene, None

    @staticmethod
    def _projection(pack: CameraPack) -> np.ndarray:
        projection = np.asarray(pack.projection, dtype=np.float32)
        if projection.ndim == 2:
            return projection
        if projection.shape[0] != pack.views.shape[0]:
            raise ValueError("projection batch does not match the number of cameras")
        return projection

    @staticmethod
    def _rows(projection: np.ndarray, index: np.ndarray) -> np.ndarray:
        if projection.ndim == 2:
            return projection
        return projection[index]
