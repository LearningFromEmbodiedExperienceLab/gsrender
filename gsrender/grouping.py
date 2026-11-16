"""Where cameras sit on a trajectory, and how a pack is split into render groups."""

from __future__ import annotations

from typing import Protocol

import numpy as np


def pack_offsets(count: int, span: float, rng: np.random.Generator) -> np.ndarray:
    if count < 1:
        raise ValueError("Need at least one camera")
    if span < 0:
        raise ValueError("pack span must be non-negative")
    if count == 1 or span == 0:
        return np.zeros(count, dtype=np.float64)
    return np.sort(rng.uniform(0.0, span, size=count))


def scattered_offsets(count: int, span: float) -> np.ndarray:
    """Even spacing along the path, from the start out to ``span`` seconds."""
    if count < 1:
        raise ValueError("Need at least one camera")
    if count == 1 or span <= 0:
        return np.zeros(count, dtype=np.float64)
    return np.linspace(0.0, span, count)


def group_by_gap(positions: np.ndarray, gap: float) -> list[np.ndarray]:
    """Partition cameras so each member is within ``gap`` metres of the group's seed."""
    remaining = set(range(int(positions.shape[0])))
    groups = []
    while remaining:
        seed = min(remaining)
        origin = positions[seed]
        members = [index for index in sorted(remaining) if float(np.linalg.norm(positions[index] - origin)) <= gap]
        groups.append(np.asarray(members, dtype=np.int64))
        remaining.difference_update(members)
    return groups


def resolve_offsets(count: int, args, duration: float) -> tuple[np.ndarray, float]:
    if args.scattered:
        span = max(0.0, duration - (args.warmup + args.steps - 1) * args.dt)
        return scattered_offsets(count, span), span
    return pack_offsets(count, args.pack_span, np.random.default_rng(args.seed)), args.pack_span



class CameraPlacement(Protocol):
    """Times, in trajectory seconds, for one step's cameras."""

    def offsets(self, count: int, duration: float, steps: int, dt: float, warmup: int) -> tuple[np.ndarray, float]:
        """Return per-camera time offsets and the span those offsets cover."""


class PackPlacement:
    """Cameras drawn from a short window at the start of the path."""

    def __init__(self, span: float = 1.0, seed: int = 0):
        if span < 0:
            raise ValueError("pack span must be non-negative")
        self.span = span
        self.seed = seed

    def offsets(self, count: int, duration: float, steps: int, dt: float, warmup: int) -> tuple[np.ndarray, float]:
        del duration, steps, dt, warmup
        return pack_offsets(count, self.span, np.random.default_rng(self.seed)), self.span


class ScatteredPlacement:
    """Cameras spaced so the last one reaches the path end on the final step."""

    def offsets(self, count: int, duration: float, steps: int, dt: float, warmup: int) -> tuple[np.ndarray, float]:
        span = max(0.0, duration - (warmup + steps - 1) * dt)
        return scattered_offsets(count, span), span


class Grouping(Protocol):
    """Partition camera indices into batches that share one Gaussian subset."""

    def groups(self, positions: np.ndarray) -> list[np.ndarray]: ...


class SingleGrouping:
    """Every camera in the pack is one render group."""

    def groups(self, positions: np.ndarray) -> list[np.ndarray]:
        return [np.arange(int(positions.shape[0]), dtype=np.int64)]


class GapGrouping:
    """Each group stays within ``gap`` metres of its seed camera."""

    def __init__(self, gap: float = 40.0):
        if gap < 0:
            raise ValueError("group gap must be non-negative")
        self.gap = gap

    def groups(self, positions: np.ndarray) -> list[np.ndarray]:
        return group_by_gap(positions, self.gap)
