"""Locations shared by the library and the command-line scripts."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parent
REPO = PROJECT.parent

DEFAULT_LCC2 = REPO / "render2" / "香港第二次.lcc2"
DEFAULT_MESH_DIR = REPO / "render2" / "data" / "mesh"
DEFAULT_TRAJ_DIR = REPO / "scene-viewer" / "trajectories"
DEFAULT_TRAJ = DEFAULT_TRAJ_DIR / "take-20261114-124036.json"
DEFAULT_PLY = PROJECT / "decoded" / "香港第二次-lod3.ply"
DEFAULT_LOD7 = PROJECT / "decoded" / "lod7.ply"
