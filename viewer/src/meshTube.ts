/** Crop a Z-up mesh to a tube around a viewer (Y-up) camera path. */

export type Vec3 = readonly [number, number, number];

export type Tube = {
  radius: number;
  radiusSq: number;
  segments: Array<[Vec3, Vec3]>;
  cell: number;
  buckets: Map<string, number[]>;
};

/** Inverse of the scene-viewer Rx(−90°): world Y-up (x, y, z) → mesh-local Z-up (x, −z, y). */
export function viewerPointToMeshLocal(point: Vec3): [number, number, number] {
  return [point[0], -point[2], point[1]];
}

/** Keep a vertex whenever the path has moved at least `spacing` meters, plus the last sample. */
export function decimatePolyline(points: readonly Vec3[], spacing: number): [number, number, number][] {
  if (points.length === 0) return [];
  const copy = (point: Vec3): [number, number, number] => [point[0], point[1], point[2]];
  if (!(spacing > 0) || points.length === 1) return points.map(copy);
  const out: [number, number, number][] = [copy(points[0])];
  let anchor = out[0];
  const limit = spacing * spacing;
  for (let i = 1; i < points.length - 1; i++) {
    const point = points[i];
    const dx = point[0] - anchor[0];
    const dy = point[1] - anchor[1];
    const dz = point[2] - anchor[2];
    if (dx * dx + dy * dy + dz * dz >= limit) {
      anchor = copy(point);
      out.push(anchor);
    }
  }
  const last = points[points.length - 1];
  const dx = last[0] - anchor[0];
  const dy = last[1] - anchor[1];
  const dz = last[2] - anchor[2];
  if (dx * dx + dy * dy + dz * dz > 1e-12) out.push(copy(last));
  return out;
}

export function pointSegmentDistanceSq(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
) {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const abLenSq = abx * abx + aby * aby + abz * abz;
  let t = abLenSq > 0 ? ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / abLenSq : 0;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const dx = ax + abx * t - px;
  const dy = ay + aby * t - py;
  const dz = az + abz * t - pz;
  return dx * dx + dy * dy + dz * dz;
}

export function segmentIntersectsAabb(a: Vec3, b: Vec3, min: Vec3, max: Vec3) {
  let t0 = 0;
  let t1 = 1;
  for (let axis = 0; axis < 3; axis++) {
    const delta = b[axis] - a[axis];
    if (Math.abs(delta) < 1e-12) {
      if (a[axis] < min[axis] || a[axis] > max[axis]) return false;
      continue;
    }
    let near = (min[axis] - a[axis]) / delta;
    let far = (max[axis] - a[axis]) / delta;
    if (near > far) {
      const swap = near;
      near = far;
      far = swap;
    }
    if (near > t0) t0 = near;
    if (far < t1) t1 = far;
    if (t0 > t1) return false;
  }
  return true;
}

export function buildTube(points: readonly Vec3[], radius: number): Tube {
  if (!(radius > 0) || !Number.isFinite(radius)) throw new Error('Radius must be positive');
  const simplified = decimatePolyline(points, Math.min(radius * 0.25, 1));
  const segments: Array<[Vec3, Vec3]> = [];
  for (let i = 1; i < simplified.length; i++) segments.push([simplified[i - 1], simplified[i]]);
  const cell = radius;
  const buckets = new Map<string, number[]>();
  const pad = radius + 1e-3;
  for (let segment = 0; segment < segments.length; segment++) {
    const [a, b] = segments[segment];
    const min = [Math.min(a[0], b[0]) - pad, Math.min(a[1], b[1]) - pad, Math.min(a[2], b[2]) - pad];
    const max = [Math.max(a[0], b[0]) + pad, Math.max(a[1], b[1]) + pad, Math.max(a[2], b[2]) + pad];
    const x0 = Math.floor(min[0] / cell);
    const x1 = Math.floor(max[0] / cell);
    const y0 = Math.floor(min[1] / cell);
    const y1 = Math.floor(max[1] / cell);
    const z0 = Math.floor(min[2] / cell);
    const z1 = Math.floor(max[2] / cell);
    for (let x = x0; x <= x1; x++) {
      for (let y = y0; y <= y1; y++) {
        for (let z = z0; z <= z1; z++) {
          const key = `${x},${y},${z}`;
          const list = buckets.get(key);
          if (list) list.push(segment);
          else buckets.set(key, [segment]);
        }
      }
    }
  }
  return { radius, radiusSq: radius * radius, segments, cell, buckets };
}

export function tubeDistanceSq(tube: Tube, x: number, y: number, z: number) {
  return closestOnTube(tube, x, y, z).distSq;
}

/** Closest point on the path. `up` is its Z, which is viewer up in mesh-local space. */
export function closestOnTube(tube: Tube, x: number, y: number, z: number) {
  const list = tube.buckets.get(`${Math.floor(x / tube.cell)},${Math.floor(y / tube.cell)},${Math.floor(z / tube.cell)}`);
  if (!list) return { distSq: Infinity, up: 0 };
  let best = Infinity;
  let up = 0;
  for (const segment of list) {
    const [a, b] = tube.segments[segment];
    const hit = closestOnSegment(x, y, z, a[0], a[1], a[2], b[0], b[1], b[2]);
    if (hit.distSq < best) {
      best = hit.distSq;
      up = hit.up;
    }
  }
  return { distSq: best, up };
}

function closestOnSegment(
  px: number, py: number, pz: number,
  ax: number, ay: number, az: number,
  bx: number, by: number, bz: number,
) {
  const abx = bx - ax;
  const aby = by - ay;
  const abz = bz - az;
  const abLenSq = abx * abx + aby * aby + abz * abz;
  let t = abLenSq > 0 ? ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / abLenSq : 0;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const dx = ax + abx * t - px;
  const dy = ay + aby * t - py;
  const dz = az + abz * t - pz;
  return { distSq: dx * dx + dy * dy + dz * dz, up: az + abz * t };
}

/** True when the box is close enough that a triangle inside it might meet the tube. */
export function aabbHitsTube(tube: Tube, min: Vec3, max: Vec3) {
  const radius = tube.radius;
  const expandedMin: Vec3 = [min[0] - radius, min[1] - radius, min[2] - radius];
  const expandedMax: Vec3 = [max[0] + radius, max[1] + radius, max[2] + radius];
  for (const [a, b] of tube.segments) {
    if (segmentIntersectsAabb(a, b, expandedMin, expandedMax)) return true;
  }
  return false;
}

/**
 * Triangle ids whose three vertices lie inside the tube.
 * `indices` is null when `positions` is already a triangle list.
 */
export function trianglesInTube(
  tube: Tube,
  positions: ArrayLike<number>,
  indices: ArrayLike<number> | null,
  above = Infinity,
) {
  const triangleCount = indices ? (indices.length / 3) | 0 : (positions.length / 9) | 0;
  const vertexCount = (positions.length / 3) | 0;
  const inside = new Uint8Array(vertexCount);
  const known = new Uint8Array(vertexCount);
  const within = (vertex: number) => {
    if (known[vertex]) return inside[vertex] === 1;
    known[vertex] = 1;
    const offset = vertex * 3;
    const closest = closestOnTube(tube, positions[offset], positions[offset + 1], positions[offset + 2]);
    const near = closest.distSq <= tube.radiusSq && positions[offset + 2] - closest.up <= above;
    inside[vertex] = near ? 1 : 0;
    return near;
  };
  let count = 0;
  for (let triangle = 0; triangle < triangleCount; triangle++) {
    const base = triangle * 3;
    const a = indices ? indices[base] : base;
    const b = indices ? indices[base + 1] : base + 1;
    const c = indices ? indices[base + 2] : base + 2;
    if (within(a) && within(b) && within(c)) count++;
  }
  const ids = new Uint32Array(count);
  let write = 0;
  for (let triangle = 0; triangle < triangleCount; triangle++) {
    const base = triangle * 3;
    const a = indices ? indices[base] : base;
    const b = indices ? indices[base + 1] : base + 1;
    const c = indices ? indices[base + 2] : base + 2;
    if (inside[a] && inside[b] && inside[c]) ids[write++] = triangle;
  }
  return ids;
}
