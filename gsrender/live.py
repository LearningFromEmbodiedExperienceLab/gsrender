"""GPU RGB and depth rendering for live cameras on a static Gaussian cloud."""

from collections import OrderedDict, defaultdict
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from .visibility import CellVisibility
from .render import GsplatScene, ply_gsplat_tensors, prepare_gsplat_toolkit


class LiveGaussianRenderer:
    """Render OpenCV world-to-camera matrices into caller-owned NHWC buffers.

    Spatial cells own reusable Gaussian subsets. Temporal culling optionally
    tightens each subset to the union of buffered camera frusta. Only camera
    metadata and voxel bounds cross to the host. Images stay on the device.
    """

    def __init__(
        self, source: str | Path, device: torch.device | str, *,
        cell_size: float = 12.0, cache_cells: int = 12, batch_size: int = 32,
        radius_clip: float = 0.0, tile_size: int = 16, temporal_culling: bool = False,
    ):
        if not isfinite(cell_size) or cell_size <= 0 or min(cache_cells, batch_size) < 1:
            raise ValueError("Cell size, cache size, and camera batch size must be positive")
        if not isfinite(radius_clip) or radius_clip < 0:
            raise ValueError("Radius clip must be finite and nonnegative")
        if tile_size not in (4, 8, 16):
            raise ValueError("Raster tile size must be 4, 8, or 16")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Live Gaussian rendering requires CUDA")
        prepare_gsplat_toolkit()
        self.scene = GsplatScene(ply_gsplat_tensors(Path(source).expanduser(), device))
        self._support = self.scene.scales.amax(dim=-1).mul_(4.0)
        self._cell_size = cell_size
        self._cache_cells = cache_cells
        self._batch_size = batch_size
        self._radius_clip = radius_clip
        self._tile_size = tile_size
        self._temporal_culling = temporal_culling
        self._subsets = OrderedDict()

    def render_rgb(
        self, views: torch.Tensor, intrinsics: torch.Tensor, *,
        near: float, far: float, out: torch.Tensor,
        active: torch.Tensor | None = None, alpha_out: torch.Tensor | None = None,
    ) -> None:
        """Update active rows of an RGB buffer."""
        self.render(
            views, intrinsics, near=near, far=far,
            rgb_out=out, active=active, alpha_out=alpha_out,
        )

    @torch.inference_mode()
    def render(
        self, views: torch.Tensor, intrinsics: torch.Tensor, *,
        near: float, far: float, rgb_out: torch.Tensor | None = None,
        depth_out: torch.Tensor | None = None, min_alpha: float = 0.1,
        active: torch.Tensor | None = None, alpha_out: torch.Tensor | None = None,
    ) -> None:
        """Update active rows of RGB [N,H,W,3] and expected depth [N,H,W].

        Intrinsics are shared and immutable for each tensor. Depth is measured
        along the camera axis. Coverage below min_alpha gives zero depth.
        Inactive rows retain their values.
        """
        if rgb_out is None and depth_out is None:
            raise ValueError("Request an RGB or depth output")
        count, height, width = rgb_out.shape[:3] if rgb_out is not None else depth_out.shape
        if rgb_out is not None and (
            rgb_out.shape != (count, height, width, 3) or rgb_out.dtype != torch.uint8
        ):
            raise ValueError("RGB output must have shape [N,H,W,3] and dtype uint8")
        if depth_out is not None and (
            depth_out.shape != (count, height, width)
            or depth_out.dtype not in (torch.float16, torch.float32)
            or not 0 < min_alpha <= 1
            or far > torch.finfo(depth_out.dtype).max
        ):
            raise ValueError("Expected [N,H,W] FP16 or FP32 depth, representable far plane, and min_alpha in (0,1]")
        if views.shape != (count, 4, 4):
            raise ValueError("Expected camera matrices [N,4,4]")
        mode = "ED" if rgb_out is None else "RGB" if depth_out is None else "RGB+ED"
        if (
            intrinsics.shape != (3, 3) or intrinsics.dtype != torch.float32
            or views.dtype != torch.float32 or not 0 < near < far < float("inf")
        ):
            raise ValueError("Expected one 3x3 pinhole matrix and finite ordered clip planes")
        device = self.scene.means.device
        if any(value is not None and value.device != device for value in (views, intrinsics, rgb_out, depth_out)):
            raise ValueError("Camera and output tensors must be on the Gaussian scene device")
        if active is not None and (
            active.shape != (count,) or active.dtype != torch.bool or active.device != device
        ):
            raise ValueError("Active rows must be an on-device boolean mask of shape [N]")
        if alpha_out is not None and (
            alpha_out.shape != (count, height, width)
            or alpha_out.dtype != torch.float32 or alpha_out.device != device
        ):
            raise ValueError("Alpha output must be an on-device float32 tensor of shape [N,H,W]")
        grouped = defaultdict(list)
        if self._temporal_culling:
            data = views[:, :3].reshape(count, 12)
            if active is not None:
                data = torch.cat((data, active[:, None]), dim=1)
            host = data.cpu().numpy()
            active_ids = range(count) if active is None else np.flatnonzero(host[:, 12])
            if not len(active_ids):
                return
            poses = host[:, :12].reshape(count, 3, 4)
            rotations = poses[:, :, :3]
            positions = -np.einsum("nji,nj->ni", rotations, poses[:, :, 3])
            cells = np.floor(positions / self._cell_size).astype(np.int64)
            for index, cell in zip(active_ids, cells[active_ids].tolist()):
                grouped[tuple(cell)].append(int(index))
        else:
            rotation = views[:, :3, :3]
            centers = -(rotation.transpose(-2, -1) @ views[:, :3, 3:4]).squeeze(-1)
            cells = torch.floor(centers / self._cell_size).to(torch.int32)
            if active is not None:
                cells = torch.cat((cells, active.reshape(-1, 1).to(torch.int32)), dim=-1)
            for index, row in enumerate(cells.tolist()):
                if active is None or row[3]:
                    grouped[tuple(row[:3])].append(index)
        if not grouped:
            return

        # Account for the diagonal ray as well as splat extent. Camera rotation
        # and small changes of position within a cell do not invalidate the subset.
        key = (count, width, height, near, far, intrinsics.data_ptr())
        if getattr(self, "_projection_key", None) != key or self._intrinsics is not intrinsics:
            fx, fy = intrinsics.diagonal()[:2].tolist()
            cx, cy = intrinsics[:2, 2].tolist()
            slope_x = max(abs(cx), abs(width - cx)) / fx
            slope_y = max(abs(cy), abs(height - cy)) / fy
            reach = far * (1 + slope_x**2 + slope_y**2)**0.5
            self._cell_extent = self._support + reach + self._cell_size / 2
            if self._temporal_culling:
                # gsplat's pinhole Jacobian clamps off-axis slopes to the image
                # extent plus 0.3 half-FOV. Allow for its 3.33-sigma footprint,
                # pixel-space blur (eps2d=0.3), and outward pixel rounding.
                self._scale_factor = 3.33 * (1 + max(
                    slope_x + 0.15 * width / fx, slope_y + 0.15 * height / fy,
                )**2)**0.5
                planes = np.array([
                    [1, 0, (cx + 3) / fx], [-1, 0, (width - cx + 3) / fx],
                    [0, 1, (cy + 3) / fy], [0, -1, (height - cy + 3) / fy],
                    [0, 0, 1], [0, 0, -1],
                ], dtype=np.float32)
                self._planes = planes / np.linalg.norm(planes, axis=1, keepdims=True)
                self._offsets = np.array([0, 0, 0, 0, -near, far], dtype=np.float32)
            self._projection_key = key
            self._intrinsics = intrinsics
            self._subsets.clear()

        for cell, members in grouped.items():
            if cell in self._subsets:
                self._subsets.move_to_end(cell)
            else:
                if len(self._subsets) == self._cache_cells:
                    self._subsets.popitem(last=False)
                mask = torch.ones_like(self._support, dtype=torch.bool)
                for axis, coordinate in enumerate(cell):
                    center = (coordinate + 0.5) * self._cell_size
                    mask &= (self.scene.means[:, axis] - center).abs() <= self._cell_extent
                scene = self.scene[mask.nonzero().flatten()]
                self._subsets[cell] = (
                    CellVisibility(scene, self._planes, self._offsets, self._scale_factor, count)
                    if self._temporal_culling else scene
                )
            scene = self._subsets[cell]
            if self._temporal_culling:
                scene = scene.subset_for(members, positions[members], rotations[members])
            for start in range(0, len(members), self._batch_size):
                ids = torch.tensor(members[start:start + self._batch_size], device=device)
                image, alpha = scene.render_images(
                    views.index_select(0, ids),
                    intrinsics.expand(len(ids), -1, -1).contiguous(),
                    width, height, near, far, min_radius_2d=self._radius_clip,
                    mode=mode, tile_size=self._tile_size,
                )
                alpha = alpha.squeeze(-1)
                if rgb_out is not None:
                    rgb = image[..., :3]
                    rgb_out.index_copy_(0, ids, (rgb.clamp(0, 1) * 255 + 0.5).to(torch.uint8))
                if depth_out is not None:
                    depth = image[..., -1]
                    valid = (alpha >= min_alpha) & (depth > 0) & (depth <= far)
                    depth_out.index_copy_(0, ids, torch.where(valid, depth, 0).to(depth_out.dtype))
                if alpha_out is not None:
                    alpha_out.index_copy_(0, ids, alpha)
