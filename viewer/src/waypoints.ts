/** Camera samples from mesh hits. Viewer frame: Y up, camera looks along −Z. */

import { Matrix4, Quaternion, Vector3 } from 'three';
import type { TrajectorySample } from './trajectory';

export type Vec3 = readonly [number, number, number];

const eye = new Vector3();
const target = new Vector3();
const up = new Vector3(0, 1, 0);
const matrix = new Matrix4();
const quaternion = new Quaternion();

/** Move off the surface along the normal that faces the camera. */
export function eyeAboveSurface(point: Vec3, normal: Vec3, rayDirection: Vec3, height: number): [number, number, number] {
  let x = normal[0];
  let y = normal[1];
  let z = normal[2];
  if (x * rayDirection[0] + y * rayDirection[1] + z * rayDirection[2] > 0) {
    x = -x; y = -y; z = -z;
  }
  const length = Math.hypot(x, y, z) || 1;
  const scale = height / length;
  return [point[0] + x * scale, point[1] + y * scale, point[2] + z * scale];
}

/** xyzw quaternion of a viewer camera at `from` looking at `to`. */
export function lookQuaternion(from: Vec3, to: Vec3): [number, number, number, number] {
  eye.set(from[0], from[1], from[2]);
  target.set(to[0], to[1], to[2]);
  matrix.lookAt(eye, target, up);
  quaternion.setFromRotationMatrix(matrix);
  return [quaternion.x, quaternion.y, quaternion.z, quaternion.w];
}

/** Times follow path length at `speed` scene units per second. Each pose looks toward the next point. */
export function samplesFromWaypoints(points: readonly Vec3[], speed: number): TrajectorySample[] {
  if (!(speed > 0) || !Number.isFinite(speed)) throw new Error('Speed must be positive');
  if (!points.length) return [];
  const samples: TrajectorySample[] = [];
  let distance = 0;
  for (let index = 0; index < points.length; index++) {
    const point = points[index];
    if (index > 0) {
      const previous = points[index - 1];
      distance += Math.hypot(point[0] - previous[0], point[1] - previous[1], point[2] - previous[2]);
    }
    const ahead = index + 1 < points.length ? points[index + 1] : null;
    const behind = index > 0 ? points[index - 1] : point;
    const look = ahead ?? [
      point[0] + (point[0] - behind[0]),
      point[1] + (point[1] - behind[1]),
      point[2] + (point[2] - behind[2] || -1),
    ];
    samples.push({
      t: distance / speed,
      T: [point[0], point[1], point[2]],
      R: lookQuaternion(point, look),
    });
  }
  return samples;
}
