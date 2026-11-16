# test_fvdb_rendering

Gaussian rendering for a camera trajectory recorded in the scene-viewer. The reusable piece is the `gsrender` package. Scripts under `gsrender/cli` are thin entry points. Generated images and meshes go in `decoded/` (gitignored).

Run commands from this directory so Python can import `gsrender`.

## Layout

| Path | Role |
|---|---|
| `gsrender/pipeline.py` | `RenderPipeline`: group, cull, and render the camera packs a caller supplies |
| `gsrender/grouping.py` | How a caller places cameras on a path, and how one pack is split |
| `gsrender/culling.py` | Which Gaussians each group keeps |
| `gsrender/render.py` | Load a PLY, render frames, write video, batch timing |
| `gsrender/decode.py`, `sog.py`, `lcc2.py`, `ply.py` | LCC2 / SOG → 3DGS PLY |
| `gsrender/mesh.py` | Merge the scan's mesh chunks into one terrain |
| `gsrender/viz/topdown.py` | XZ drawing of cull boxes and frustums |
| `gsrender/cli/` | Command-line scripts |
| `tests/` | Unit tests, no GPU required except the mean-grid cases (CPU tensors) |

## Pipeline

```python
from gsrender import CameraPack, FrustumCull, GapGrouping, RenderPipeline

pipeline = RenderPipeline(
    scene,  # Gaussian cloud already on CUDA
    grouping=GapGrouping(gap=40),
    culling=FrustumCull(view_radius=10, slack=2, fov=65, pad_deg=15),
)
report = pipeline.run(packs, warmup=2)
```

Each `CameraPack` is one instant: world-to-camera matrices, world positions, look directions, and the pinhole matrix. The caller builds that sequence. A recorded trajectory and a placement are one way to do it; `bench_sim` does that outside the pipeline. `culling=None` keeps the full cloud. `grouping` defaults to one group. A `GapGrouping` builds one subset per group. Any other grouping reuses one subset until the cameras leave its slack region.

| Placement | Cameras |
|---|---|
| `PackPlacement(span, seed)` | Random times inside the first `span` seconds |
| `ScatteredPlacement()` | Even times; the last camera reaches the path end on the final step |

| Grouping | Subsets |
|---|---|
| `SingleGrouping` | One subset for the whole pack |
| `GapGrouping(gap)` | A new group whenever a camera is more than `gap` metres from the group's seed |

| Culling | Gaussians kept |
|---|---|
| `AabbCull` | Box around the cameras, padded by the view radius and slack, including a look-ahead |
| `SphereCull` | Ball of radius `view_radius + slack` at each camera |
| `CapsuleCull` | AABB on the first sample, then a capsule along the step's velocity |
| `FrustumCull` | Pinhole wedge out to `view_radius + slack`, with `pad_deg` extra. A mean grid skips distant Gaussians. Without view matrices it falls back to the AABB |

`FrustumCull` rebuilds when the heading turns by more than `pad_deg`. `CapsuleCull` rebuilds when a camera steps sideways out of the capsule.

## Scripts

```sh
python -m gsrender.cli.decode_lcc2 --list
python -m gsrender.cli.decode_lcc2 --lod 7 --out decoded/lod7.ply

python -m gsrender.cli.merge_mesh --out decoded/terrain.ply

python -m gsrender.cli.render_trajectory \
  --ply decoded/lod7.ply \
  --trajectory ../scene-viewer/trajectories/take-20261114-124036.json \
  --fps 30 --speed 1 --width 1280 --height 720 \
  --out decoded/fvdb-trajectory.mp4
```

Decode defaults to **Y-up** (the viewer's −90° about X). `--z-up` keeps scan coordinates. `--lod 0` is the finest level. The terrain merge welds chunk boundaries at 0.1 mm (`--weld 0` leaves them) and writes `terrain.json` with the EPSG:32650 offset. `--format stl` or `--format obj` writes those instead of a binary PLY. UTM is `z-up local + zUpOffset`, and z-up local is `(x, -z, y)` of the Y-up mesh.

`render_trajectory` turns viewer OpenGL cameras (look −Z, Y-up) into the OpenCV convention fvdb expects. Frame time is `t = i * speed / fps`. Omit `--trajectory` to use the latest JSON in `scene-viewer/trajectories/`.

## Benchmarks

Simulation pack, stepping the trajectory. This prints the chosen cull and, unless `--no-compare`, the same pack on the full cloud:

```sh
python -m gsrender.cli.bench_sim \
  --ply decoded/香港第二次-lod3.ply \
  --trajectory ../scene-viewer/trajectories/take-20261114-124036.json \
  --grouping gap --group-gap 40 --culling frustum -n 16
```

`--culling` is `aabb` (default), `sphere`, `capsule`, `frustum`, `none`, or `all`. `--grouping single` is the default pack; `--grouping gap` is the spatially split pack. `--scattered` replaces the tight pack with cameras spread along the path. `--sweep` tries 8, 16, 32, 64, and 128 cameras and stops when the cull does not fit. `--backend gsplat` uses `gsplat.rasterization()` on the same cull masks; `--backend both` runs fvdb first, then gsplat, and prints the render-time ratio. Each row includes the peak GPU allocation for that run, counted from when the cull grid is built through the last step. The scene is already resident, so the peak is the cloud plus the render. A top-down HTML of the boxes and frustums is written to `decoded/sim-topdown.html`.

```sh
python -m gsrender.cli.bench_sim --backend both --culling frustum -n 16
```

One batched render, sweeping the projected-radius clip, including gsplat:

```sh
python -m gsrender.cli.render_trajectory --bench -n 64 \
  --ply decoded/lod7.ply \
  --trajectory ../scene-viewer/trajectories/take-20261114-124036.json
python -m gsrender.cli.render_trajectory --bench -n 64 --backend both --min-radius-2d 0 2 3
```

The simulation benchmark was timed with fvdb-core 0.6. This project's venv may instead have the 0.5.1 wheel that matches torch 2.11. Use the interpreter that has the build you want to measure.

## fvdb in this venv

Torch here is **2.11 + CUDA 13.0**. Install the matching wheel, then the Python package with `--no-deps`, so pip does not replace torch or pull SAM2 / colmap:

```sh
uv pip install "fvdb-core==0.5.1+pt211.cu130" \
  --extra-index-url https://d36m13axqqhiit.cloudfront.net/simple \
  --index-strategy unsafe-best-match
uv pip install "fvdb-reality-capture==0.5.0" --no-deps
```

`fvdb-reality-capture` 0.6 wants `fvdb-core>=0.6` (`pt210` wheels). Stay on 0.5.1 if torch must remain 2.11.

## Checks

```sh
python -m unittest tests.test_cameras tests.test_mesh tests.test_decode tests.test_sim_cull
```
