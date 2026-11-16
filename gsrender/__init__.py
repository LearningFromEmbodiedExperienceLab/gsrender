"""Render camera packs with a grouping and a cull strategy.

The caller decides where the cameras are and how they move, then hands each
instant to the pipeline as a :class:`CameraPack`:

    pipeline = RenderPipeline(
        scene,
        grouping=GapGrouping(gap=40),
        culling=FrustumCull(view_radius=10, slack=2, fov=65, pad_deg=15),
    )
    report = pipeline.run(packs, warmup=2)
"""

from gsrender.cameras import load_trajectory, pinhole_matrix, poses_at_times, poses_for_video
from gsrender.culling import AabbCull, CapsuleCull, FrustumCull, SphereCull, cull_strategy
from gsrender.grouping import GapGrouping, PackPlacement, ScatteredPlacement, SingleGrouping
from gsrender.pipeline import CameraPack, RenderPipeline, RenderSettings

__all__ = [
    "CameraPack",
    "AabbCull",
    "CapsuleCull",
    "FrustumCull",
    "GapGrouping",
    "PackPlacement",
    "RenderPipeline",
    "RenderSettings",
    "ScatteredPlacement",
    "SingleGrouping",
    "SphereCull",
    "cull_strategy",
    "load_trajectory",
    "pinhole_matrix",
    "poses_at_times",
    "poses_for_video",
]
