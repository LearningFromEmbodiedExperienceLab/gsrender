"""Conservative frustum reuse for live pinhole cameras."""

import numpy as np
import torch


class CellVisibility:
    """Reuse visibility of 2 m voxels while a camera stays near its anchor pose."""

    translation = 0.5  # meters
    angle = np.deg2rad(10)
    voxel_size = 2.0

    def __init__(self, scene, planes, offsets, scale_factor, count):
        self.scene = scene
        self.planes = planes
        self.offsets = offsets
        self.selection = None
        self.subset = scene
        voxels = torch.floor(scene.means / self.voxel_size).to(torch.int32)
        occupied, self.inverse = torch.unique(voxels, dim=0, return_inverse=True)
        centers = (occupied.float() + 0.5) * self.voxel_size
        support = scene.scales.amax(dim=-1) * scale_factor
        radii = support.new_zeros(len(occupied))
        radii.scatter_reduce_(0, self.inverse, support, reduce="amax")
        self.centers = centers.cpu().numpy()
        self.radii = radii.cpu().numpy() + 0.5 * np.sqrt(3.) * self.voxel_size
        self.chord = 2 * np.sin(self.angle / 2)
        self.min_trace = 1 + 2 * np.cos(self.angle)

        self.eyes = np.zeros((count, 3), dtype=np.float32)
        # Trace of the zero matrix fails the first rotation check for every row.
        self.rotations = np.zeros((count, 3, 3), dtype=np.float32)
        self.masks = np.empty((count, (len(occupied) + 7) // 8), dtype=np.uint8)

    def subset_for(self, ids, positions, rotations):
        delta = positions - self.eyes[ids]
        traces = np.einsum("nij,nij->n", rotations, self.rotations[ids])
        stale = (np.einsum("ni,ni->n", delta, delta) > self.translation**2) | (traces < self.min_trace)
        changed = np.asarray(ids)[stale]
        eyes, orientations = positions[stale], rotations[stale]
        self.eyes[changed] = eyes
        self.rotations[changed] = orientations
        # Limit scratch memory during a simultaneous reset. Signed distances
        # are in meters. A rotation about the eye can move a voxel center by
        # at most the chord of the angle times its distance from the eye.
        for start in range(0, len(changed), 16):
            rows = slice(start, start + 16)
            rel = self.centers - eyes[rows, None]
            margin = self.radii + self.translation + self.chord * np.linalg.norm(rel, axis=2) + 1e-4
            normals = self.planes @ orientations[rows]
            distances = rel @ normals.transpose(0, 2, 1) + self.offsets
            visible = (distances >= -margin[:, :, None]).all(axis=2)
            self.masks[changed[rows]] = np.packbits(visible, axis=1)

        selected = np.bitwise_or.reduce(self.masks[ids])
        # A partial refresh often fits inside the last full batch's subset.
        if self.selection is None or (selected & ~self.selection).any():
            keep = np.unpackbits(selected, count=len(self.centers)).astype(bool)
            keep = torch.as_tensor(keep, device=self.inverse.device)
            indices = keep[self.inverse].nonzero().flatten()
            self.subset = self.scene[indices]
            self.selection = selected
        return self.subset
