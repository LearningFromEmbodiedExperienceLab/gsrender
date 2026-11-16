"""Top-down drawing of cull boxes and frustums. No GPU."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gsrender.cameras import interpolate_pose, poses_at_times
from gsrender.culling import frustum_xz, gaussian_aabb, needs_recull

def trace_boxes(trajectory: dict, offsets: np.ndarray, steps: int, dt: float, view_radius: float, slack: float) -> list[dict]:
    """World XZ of the pack, its cull box, and each camera frustum for each step. No GPU."""
    duration = float(trajectory["samples"][-1]["t"])
    fov = float(trajectory["fov"])
    anchor = None
    was_at_end = False
    box = None
    frames = []
    for step in range(steps):
        raw = step * dt + offsets
        at_end = bool(np.any(raw >= duration))
        times = np.clip(raw, 0.0, duration)
        views, positions, forwards = poses_at_times(trajectory, times)
        ended_now = at_end and not was_at_end
        recull = needs_recull(positions, anchor, slack, ended_now)
        if recull:
            lo, hi = gaussian_aabb(positions, forwards, view_radius, slack)
            anchor = positions.copy()
            box = [float(lo[0]), float(hi[0]), float(lo[2]), float(hi[2])]
        was_at_end = at_end
        wedges = [np.round(frustum_xz(view, fov, view_radius), 2).tolist() for view in views]
        frames.append(
            {
                "step": step,
                "t": float(step * dt),
                "recull": recull,
                "end": at_end,
                "box": box,
                "cams": np.round(positions[:, [0, 2]], 2).tolist(),
                "frustums": wedges,
            }
        )
    return frames


def topdown_payload(trajectory: dict, offsets: np.ndarray, steps: int, dt: float, view_radius: float, slack: float) -> dict:
    duration = float(trajectory["samples"][-1]["t"])
    frames = trace_boxes(trajectory, offsets, steps, dt, view_radius, slack)
    path = []
    for index in range(121):
        position, _quat = interpolate_pose(trajectory["samples"], duration * index / 120)
        path.append([round(float(position[0]), 1), round(float(position[2]), 1)])
    boxes: list[list[float]] = []
    index_of: dict[tuple[float, ...], int] = {}
    packed = []
    for frame in frames:
        key = tuple(round(value, 1) for value in frame["box"])
        if key not in index_of:
            index_of[key] = len(boxes)
            boxes.append(list(key))
        packed.append(
            {
                "t": round(frame["t"], 1),
                "recull": frame["recull"],
                "end": frame["end"],
                "b": index_of[key],
                "f": [[[round(x, 1), round(z, 1)] for x, z in triangle] for triangle in frame["frustums"]],
            }
        )
    return {
        "fov": float(trajectory["fov"]),
        "reculls": sum(frame["recull"] for frame in frames),
        "path": path,
        "boxes": boxes,
        "frames": packed,
    }


_TOPDOWN_HTML = """<!DOCTYPE html>
<meta charset="utf-8">
<title>Cull boxes and frustums</title>
<style>
  body { font: 15px/1.4 system-ui, sans-serif; margin: 24px; }
  svg { width: 100%; height: 70vh; display: block; background: #111; }
  .box { fill: none; stroke: #7eb6ff; }
  .box.current { fill: rgba(126, 182, 255, 0.16); stroke-width: 2; }
  .frustum { fill: rgba(255, 159, 64, 0.35); stroke: #ff9f40; }
  .path { fill: none; stroke: #eee; stroke-width: 1.5; }
  label { display: block; margin-top: 12px; }
</style>
<h1>Boxes and frustums</h1>
<p>X–Z plane, Y up. Orange wedges are the 65° frustums out to __RADIUS__ m. Blue rectangles are cull boxes.</p>
<svg id="stage" role="img" aria-label="Cull boxes and camera frustums"></svg>
<label>Step <output id="readout"></output>
  <input id="step" type="range" min="0" max="0" value="0" style="width:100%">
</label>
<script type="application/json" id="data">__DATA__</script>
<script>
const svg = document.getElementById("stage");
const data = JSON.parse(document.getElementById("data").textContent);
const slider = document.getElementById("step");
const readout = document.getElementById("readout");
const ns = "http://www.w3.org/2000/svg";
slider.max = String(data.frames.length - 1);
slider.value = slider.max;
function el(name, attrs) {
  const node = document.createElementNS(ns, name);
  for (const key of Object.keys(attrs)) node.setAttribute(key, attrs[key]);
  return node;
}
let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
function take(x, z) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, z); z1 = Math.max(z1, z); }
data.boxes.forEach(b => { take(b[0], b[2]); take(b[1], b[3]); });
data.frames.forEach(f => f.f.forEach(tri => tri.forEach(p => take(p[0], p[1]))));
x0 -= 4; x1 += 4; z0 -= 4; z1 += 4;
function paint() {
  const width = Math.max(320, svg.clientWidth || 900);
  const height = Math.max(320, svg.clientHeight || 640);
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const margin = 28;
  const scale = Math.min((width - margin * 2) / (x1 - x0), (height - margin * 2) / (z1 - z0));
  const ox = margin + ((width - margin * 2) - (x1 - x0) * scale) / 2;
  const oy = margin + ((height - margin * 2) - (z1 - z0) * scale) / 2;
  const X = x => ox + (x - x0) * scale;
  const Y = z => oy + (z1 - z) * scale;
  const step = Number(slider.value);
  const frame = data.frames[step];
  const shown = {};
  for (let i = 0; i <= step; i++) if (data.frames[i].recull) shown[data.frames[i].b] = true;
  Object.keys(shown).forEach(key => {
    const b = data.boxes[key];
    const current = frame.b === Number(key);
    svg.appendChild(el("rect", {
      x: X(b[0]), y: Y(b[3]), width: Math.max(1, X(b[1]) - X(b[0])), height: Math.max(1, Y(b[2]) - Y(b[3])),
      class: current ? "box current" : "box", "stroke-opacity": current ? "1" : "0.35"
    }));
  });
  frame.f.forEach(tri => {
    svg.appendChild(el("polygon", {
      points: tri.map(p => X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join(" "),
      class: "frustum"
    }));
  });
  let d = "";
  data.path.forEach(p => {
    const x = X(p[0]), y = Y(p[1]);
    if (x < -40 || x > width + 40 || y < -40 || y > height + 40) return;
    d += (d ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
  });
  svg.appendChild(el("path", { d, class: "path" }));
  const state = frame.end ? "end" : (frame.recull ? "recull" : "held");
  readout.textContent = (step + 1) + " / " + data.frames.length + " · t " + frame.t.toFixed(1) + " s · " + state;
}
slider.addEventListener("input", paint);
if (typeof ResizeObserver === "function") new ResizeObserver(paint).observe(svg);
paint();
</script>
"""


def write_topdown_html(path: Path, trajectory: dict, offsets: np.ndarray, steps: int, dt: float, view_radius: float, slack: float) -> None:
    payload = topdown_payload(trajectory, offsets, steps, dt, view_radius, slack)
    path.parent.mkdir(parents=True, exist_ok=True)
    html = _TOPDOWN_HTML.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__RADIUS__", f"{view_radius:g}")
    path.write_text(html)

