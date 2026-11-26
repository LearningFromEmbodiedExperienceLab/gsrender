import {
  DynamicDrawUsage, Group, InstancedInterleavedBuffer, InterleavedBufferAttribute,
  Mesh, MeshBasicMaterial, PerspectiveCamera, Quaternion, SphereGeometry, Vector3,
} from 'three';
import { Line2NodeMaterial } from 'three/webgpu';
import { Line2 } from 'three/addons/lines/webgpu/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';

export const MAX_SAMPLES = 50_000;
const MIN_MOVE = 1e-4;
const MIN_QUAT_DOT = 0.999999;

export type TrajectorySample = {
  t: number;
  T: [number, number, number];
  R: [number, number, number, number];
};

export type TrajectoryDocument = {
  version: 1;
  coordinateSystem: 'y-up';
  units: 'scene';
  fov: number;
  near: number;
  far: number;
  samples: TrajectorySample[];
};

const positionA = new Vector3();
const positionB = new Vector3();
const quaternionA = new Quaternion();
const quaternionB = new Quaternion();

export function poseFromCamera(camera: PerspectiveCamera): Pick<TrajectorySample, 'T' | 'R'> {
  const T = camera.position.toArray() as [number, number, number];
  const R = camera.quaternion.toArray() as [number, number, number, number];
  return { T, R };
}

function posesClose(a: Pick<TrajectorySample, 'T' | 'R'>, b: Pick<TrajectorySample, 'T' | 'R'>) {
  const dx = a.T[0] - b.T[0], dy = a.T[1] - b.T[1], dz = a.T[2] - b.T[2];
  if (dx * dx + dy * dy + dz * dz > MIN_MOVE * MIN_MOVE) return false;
  const dot = Math.abs(a.R[0] * b.R[0] + a.R[1] * b.R[1] + a.R[2] * b.R[2] + a.R[3] * b.R[3]);
  return dot >= MIN_QUAT_DOT;
}

export function interpolateSample(samples: TrajectorySample[], t: number, camera: PerspectiveCamera) {
  if (!samples.length) return;
  if (t <= samples[0].t || samples.length === 1) {
    camera.position.fromArray(samples[0].T);
    camera.quaternion.fromArray(samples[0].R);
    return;
  }
  const last = samples[samples.length - 1];
  if (t >= last.t) {
    camera.position.fromArray(last.T);
    camera.quaternion.fromArray(last.R);
    return;
  }
  let lo = 0, hi = samples.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = samples[lo], b = samples[hi];
  const span = b.t - a.t;
  const u = span > 0 ? (t - a.t) / span : 0;
  camera.position.copy(positionA.fromArray(a.T)).lerp(positionB.fromArray(b.T), u);
  camera.quaternion.slerpQuaternions(quaternionA.fromArray(a.R), quaternionB.fromArray(b.R), u);
}

function vector3(value: unknown): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(item => typeof item === 'number' && Number.isFinite(item))) {
    throw new Error('Each sample needs a finite 3-vector T');
  }
  return [value[0], value[1], value[2]];
}

function quaternion(value: unknown): [number, number, number, number] {
  if (!Array.isArray(value) || value.length !== 4 || !value.every(item => typeof item === 'number' && Number.isFinite(item))) {
    throw new Error('Each sample needs a finite xyzw quaternion R');
  }
  const length = Math.hypot(value[0], value[1], value[2], value[3]);
  if (length < 1e-8) throw new Error('Quaternion R must be non-zero');
  return [value[0] / length, value[1] / length, value[2] / length, value[3] / length];
}

export function parseTrajectory(data: unknown): TrajectoryDocument {
  if (!data || typeof data !== 'object') throw new Error('Trajectory must be a JSON object');
  const file = data as Record<string, unknown>;
  if (file.coordinateSystem !== 'y-up') throw new Error('Expected coordinateSystem "y-up" (viewer frame)');
  if (file.units !== 'scene') throw new Error('Expected units "scene"');
  if (typeof file.fov !== 'number' || !Number.isFinite(file.fov) || file.fov <= 0) throw new Error('Invalid fov');
  if (typeof file.near !== 'number' || !Number.isFinite(file.near) || file.near <= 0) throw new Error('Invalid near');
  if (typeof file.far !== 'number' || !Number.isFinite(file.far) || file.far <= file.near) throw new Error('Invalid far');
  if (!Array.isArray(file.samples) || file.samples.length === 0) throw new Error('Trajectory has no samples');
  if (file.samples.length > MAX_SAMPLES) throw new Error(`Trajectory exceeds ${MAX_SAMPLES} samples`);
  const samples: TrajectorySample[] = [];
  let previous = -Infinity;
  for (const item of file.samples) {
    if (!item || typeof item !== 'object') throw new Error('Invalid sample');
    const sample = item as Record<string, unknown>;
    if (typeof sample.t !== 'number' || !Number.isFinite(sample.t) || sample.t < previous) {
      throw new Error('Sample times must be finite and non-decreasing');
    }
    previous = sample.t;
    samples.push({ t: sample.t, T: vector3(sample.T), R: quaternion(sample.R) });
  }
  return {
    version: 1,
    coordinateSystem: 'y-up',
    units: 'scene',
    fov: file.fov,
    near: file.near,
    far: file.far,
    samples,
  };
}

export function suggestedTrajectoryName(now = new Date()) {
  const pad = (value: number) => String(value).padStart(2, '0');
  return `take-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
}

export function normalizeTrajectoryName(value: string) {
  const safe = value.trim().replace(/\.json$/i, '').replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[-.]+|[-.]+$/g, '');
  if (!safe || !/^[A-Za-z0-9]/.test(safe)) throw new Error('Use a name starting with a letter or digit');
  return `${safe}.json`;
}

export function serializeTrajectory(camera: PerspectiveCamera, samples: TrajectorySample[]): TrajectoryDocument {
  return {
    version: 1,
    coordinateSystem: 'y-up',
    units: 'scene',
    fov: camera.fov,
    near: camera.near,
    far: camera.far,
    samples: samples.map(sample => ({ t: sample.t, T: [...sample.T], R: [...sample.R] })),
  };
}

export class CameraTrajectory {
  samples: TrajectorySample[] = [];
  recording = false;
  playing = false;
  full = false;
  private recordOrigin = 0;
  private timeBase = 0;
  private playOrigin = 0;

  get duration() {
    return this.samples.at(-1)?.t ?? 0;
  }

  clear() {
    this.recording = false;
    this.playing = false;
    this.full = false;
    this.samples = [];
    this.timeBase = 0;
  }

  replaceSamples(samples: TrajectorySample[]) {
    this.recording = false;
    this.playing = false;
    this.full = samples.length >= MAX_SAMPLES;
    this.samples = samples.map(sample => ({ t: sample.t, T: [...sample.T], R: [...sample.R] }));
    this.timeBase = this.duration;
  }

  load(document: TrajectoryDocument) {
    this.recording = false;
    this.playing = false;
    this.full = document.samples.length >= MAX_SAMPLES;
    this.samples = document.samples.map(sample => ({ t: sample.t, T: [...sample.T], R: [...sample.R] }));
    this.timeBase = this.duration;
  }

  startRecording(now: number, camera: PerspectiveCamera) {
    this.playing = false;
    if (this.samples.length >= MAX_SAMPLES) {
      this.recording = false;
      this.full = true;
      return;
    }
    this.recording = true;
    this.recordOrigin = now;
    this.push(this.timeBase, camera, this.samples.length === 0);
  }

  stopRecording() {
    this.recording = false;
    this.timeBase = this.duration;
  }

  sample(now: number, camera: PerspectiveCamera) {
    if (!this.recording) return;
    if (this.samples.length >= MAX_SAMPLES) {
      this.recording = false;
      this.full = true;
      return;
    }
    this.push(this.timeBase + (now - this.recordOrigin) / 1000, camera, false);
  }

  startPlayback(now: number) {
    if (this.samples.length < 2) return false;
    this.stopRecording();
    this.playing = true;
    this.playOrigin = now;
    return true;
  }

  stopPlayback() {
    this.playing = false;
  }

  playbackTime(now: number) {
    if (!this.playing) return this.duration;
    return Math.min(this.duration, Math.max(0, (now - this.playOrigin) / 1000));
  }

  updatePlayback(now: number, camera: PerspectiveCamera) {
    if (!this.playing) return false;
    interpolateSample(this.samples, this.playbackTime(now), camera);
    if ((now - this.playOrigin) / 1000 >= this.duration) this.playing = false;
    return this.playing;
  }

  poseAt(t: number, camera: PerspectiveCamera) {
    interpolateSample(this.samples, t, camera);
  }

  private push(t: number, camera: PerspectiveCamera, force: boolean) {
    const pose = poseFromCamera(camera);
    const last = this.samples.at(-1);
    if (!force && last && posesClose(last, pose)) return;
    this.samples.push({ t, ...pose });
    if (this.samples.length >= MAX_SAMPLES) {
      this.recording = false;
      this.full = true;
    }
  }
}

function marker(color: number) {
  const mesh = new Mesh(new SphereGeometry(0.18, 12, 8), new MeshBasicMaterial({ color, depthTest: true }));
  mesh.visible = false;
  return mesh;
}

export class TrajectoryView {
  readonly group = new Group();
  private readonly line: Line2;
  private readonly pairs = new Float32Array((MAX_SAMPLES - 1) * 6);
  private readonly interleaved: InstancedInterleavedBuffer;
  private readonly start = marker(0x5ee0a8);
  private readonly end = marker(0xff8a7a);
  private sampleCount = 0;
  private writtenSegments = 0;
  markEverySample = false;
  private readonly dots: Mesh[] = [];
  private readonly dotMaterial = new MeshBasicMaterial({ color: 0xf0c14d, depthTest: false });

  constructor() {
    const geometry = new LineGeometry();
    this.interleaved = new InstancedInterleavedBuffer(this.pairs, 6, 1);
    this.interleaved.setUsage(DynamicDrawUsage);
    geometry.setAttribute('instanceStart', new InterleavedBufferAttribute(this.interleaved, 3, 0));
    geometry.setAttribute('instanceEnd', new InterleavedBufferAttribute(this.interleaved, 3, 3));
    geometry.instanceCount = 0;
    this.line = new Line2(geometry, new Line2NodeMaterial({
      color: 0xa5ead8,
      linewidth: 3,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    }));
    this.line.frustumCulled = false;
    this.line.renderOrder = 1000;
    this.group.add(this.line, this.start, this.end);
  }

  get segmentCount() {
    return this.line.geometry.instanceCount;
  }

  setLineWidth(pixels: number) {
    if (!(pixels > 0) || !Number.isFinite(pixels)) return;
    this.line.material.linewidth = pixels;
  }

  setVisible(visible: boolean) {
    this.group.visible = visible;
  }

  sync(samples: TrajectorySample[]) {
    const segments = Math.max(0, samples.length - 1);
    const start = samples.length < this.sampleCount ? 0 : this.writtenSegments;
    for (let i = start; i < segments; i++) {
      const from = samples[i].T;
      const to = samples[i + 1].T;
      const offset = i * 6;
      this.pairs[offset] = from[0];
      this.pairs[offset + 1] = from[1];
      this.pairs[offset + 2] = from[2];
      this.pairs[offset + 3] = to[0];
      this.pairs[offset + 4] = to[1];
      this.pairs[offset + 5] = to[2];
    }
    this.sampleCount = samples.length;
    this.writtenSegments = segments;
    this.interleaved.needsUpdate = true;
    this.line.geometry.instanceCount = segments;
    this.start.visible = samples.length > 0;
    this.end.visible = samples.length > 1;
    if (samples.length > 0) this.start.position.fromArray(samples[0].T);
    if (samples.length > 1) this.end.position.fromArray(samples[samples.length - 1].T);
    this.syncDots(samples);
  }

  private syncDots(samples: TrajectorySample[]) {
    const count = this.markEverySample ? Math.min(samples.length, 2_000) : 0;
    while (this.dots.length < count) {
      const dot = new Mesh(new SphereGeometry(0.35, 10, 8), this.dotMaterial);
      dot.renderOrder = 1000;
      this.group.add(dot);
      this.dots.push(dot);
    }
    for (let index = 0; index < this.dots.length; index++) {
      const dot = this.dots[index];
      dot.visible = index < count;
      if (dot.visible) dot.position.fromArray(samples[index].T);
    }
  }
}
