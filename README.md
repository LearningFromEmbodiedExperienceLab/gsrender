# gsrender

gsrender prepares Gaussian-splat scenes, renders trajectories and batched camera frames, and provides a standalone browser editor. Rendering uses gsplat with CUDA. Scene preparation and terrain export run on the CPU.

Run `uv sync --extra gsplat` for rendering or `uv sync` for scene preparation. Use `uv run gsrender --help` to list commands. The fVDB comparison environment lives under `benchmarks/` and pins its own Torch version.

## Scene bundles

Keep each scan in its own directory with a `scene.json` file. The manifest uses right-handed Z-up coordinates in meters. Paths are relative to the manifest.

```json
{
  "version": 1,
  "name": "Courtyard",
  "coordinateSystem": "z-up",
  "units": "meters",
  "worldFromSource": [0, 0, 0, 0, 0, 0, 1],
  "cloud": "scan.lcc2",
  "renderCloud": "cloud.ply",
  "meshChunks": ["mesh/section-01.ply", "mesh/section-02.ply"]
}
```

`worldFromSource` applies to all assets. It contains XYZ translation in meters followed by a unit XYZW quaternion. A scene may contain a cloud, binary little-endian triangle PLY chunks, or both. An LCC2 cloud keeps its original relative chunk paths. The editor also accepts splat PLY and SPZ. Set `renderCloud` to a 3DGS PLY in the same source frame when the primary cloud uses another format and you need CUDA rendering.

```sh
uv run gsrender decode --lcc2 /path/to/scan.lcc2 --list
uv run gsrender decode --lcc2 /path/to/scan.lcc2 --lod 3 --out /path/to/cloud.ply
```

## Scene editor

```sh
npm --prefix viewer ci
GSRENDER_SCENE=/path/to/scene.json GSRENDER_BIN="$PWD/.venv/bin/gsrender" npm --prefix viewer run dev
```

Open the URL printed by Vite in a WebGPU-capable browser. Record or load a trajectory, preview a mesh corridor, and save the terrain. Captures go under `captures/` beside the manifest. Set `GSRENDER_OUTPUT` to select another directory. Cloud-only scenes support camera recording and video.

Trajectory JSON stores timestamps in seconds, XYZ positions in meters, and camera-to-world XYZW quaternions in the browser’s Y-up frame. Cameras look along local −Z with local +Y up. The file also stores vertical FOV in degrees and near and far distances in meters. The trajectory’s `units` field uses the value `scene`, which denotes the bundle’s meter units.

The editor and the CLI call the same terrain exporter. With identical filter settings, both produce `terrain.ply` and `terrain.json`. The JSON stores the trajectory origins in world Z-up. NewRL projects those positions onto the mesh and checks support before using them as spawn anchors. The in-browser preview approximates the export.

```sh
uv run gsrender terrain --scene /path/to/scene.json --trajectory /path/to/take.json \
  --out /path/to/terrain --radius 3 --above 2 --edge 0.05 --speck-min 50
```

## Offline rendering

```sh
uv run gsrender render --scene /path/to/scene.json --trajectory /path/to/take.json --out take.mp4
uv run --project benchmarks gsrender bench --backend both --ply /path/to/y-up-cloud.ply --trajectory /path/to/take.json
```

NewRL imports `gsrender.live.LiveGaussianRenderer` for batched RGB and depth observations. The renderer accepts Torch camera tensors and supports rendering only active worlds.
