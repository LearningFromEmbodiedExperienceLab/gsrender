import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PerspectiveCamera } from 'three';

import {
  CameraTrajectory, TrajectoryView, interpolateSample, normalizeTrajectoryName,
  parseTrajectory, serializeTrajectory, suggestedTrajectoryName,
} from '../src/trajectory.ts';

const identity = [0, 0, 0, 1];

function cameraAt(x, y, z) {
  const camera = new PerspectiveCamera(65, 1, 0.05, 10000);
  camera.position.set(x, y, z);
  camera.quaternion.set(0, 0, 0, 1);
  camera.updateMatrixWorld(true);
  return camera;
}

test('recording stores the first pose at t=0 and skips a still camera', () => {
  const trajectory = new CameraTrajectory();
  const camera = cameraAt(1, 2, 3);
  trajectory.startRecording(0, camera);
  trajectory.sample(16, camera);
  assert.equal(trajectory.samples.length, 1);
  assert.equal(trajectory.samples[0].t, 0);
  assert.deepEqual(trajectory.samples[0].T, [1, 2, 3]);
  camera.position.set(2, 2, 3);
  trajectory.sample(500, camera);
  assert.equal(trajectory.samples.length, 2);
  assert.equal(trajectory.samples[1].t, 0.5);
});

test('resume after stop continues elapsed time from the last sample', () => {
  const trajectory = new CameraTrajectory();
  const camera = cameraAt(0, 0, 0);
  trajectory.startRecording(0, camera);
  camera.position.set(1, 0, 0);
  trajectory.sample(1000, camera);
  trajectory.stopRecording();
  assert.equal(trajectory.duration, 1);
  trajectory.startRecording(5000, camera);
  camera.position.set(2, 0, 0);
  trajectory.sample(6500, camera);
  assert.equal(trajectory.samples.at(-1).t, 2.5);
});

test('playback interpolates position and ends on the last pose', () => {
  const trajectory = new CameraTrajectory();
  const camera = cameraAt(0, 0, 0);
  trajectory.load({
    version: 1, coordinateSystem: 'y-up', units: 'scene', fov: 65, near: 0.05, far: 100,
    samples: [
      { t: 0, T: [0, 0, 0], R: identity },
      { t: 2, T: [10, 0, 0], R: identity },
    ],
  });
  interpolateSample(trajectory.samples, 1, camera);
  assert.ok(Math.abs(camera.position.x - 5) < 1e-9);
  assert.equal(trajectory.startPlayback(0), true);
  assert.equal(trajectory.updatePlayback(1000, camera), true);
  assert.ok(Math.abs(camera.position.x - 5) < 1e-9);
  assert.equal(trajectory.updatePlayback(2000, camera), false);
  assert.equal(camera.position.x, 10);
  assert.equal(trajectory.playing, false);
});

test('take names become safe json filenames', () => {
  assert.equal(normalizeTrajectoryName('Corridor A'), 'Corridor-A.json');
  assert.equal(normalizeTrajectoryName('loop.json'), 'loop.json');
  assert.match(suggestedTrajectoryName(new Date('2026-11-14T09:36:00')), /^take-20261114-/);
  assert.throws(() => normalizeTrajectoryName('..'), /letter or digit/);
});

test('serialize round-trips through parse; scanner poses.json is rejected', () => {
  const camera = cameraAt(3, 1, -2);
  const document = serializeTrajectory(camera, [{ t: 0, T: [3, 1, -2], R: identity }]);
  const parsed = parseTrajectory(JSON.parse(JSON.stringify(document)));
  assert.equal(parsed.coordinateSystem, 'y-up');
  assert.deepEqual(parsed.samples[0].T, [3, 1, -2]);
  assert.throws(() => parseTrajectory({ poses: [{ T: [0, 0, 0] }] }), /y-up/);
});

test('path view writes one thick segment and the start/end markers', () => {
  const view = new TrajectoryView();
  view.sync([{ t: 0, T: [1, 2, 3], R: identity }, { t: 1, T: [4, 5, 6], R: identity }]);
  const line = view.group.children[0];
  assert.equal(view.segmentCount, 1);
  assert.equal(line.geometry.attributes.instanceStart.getX(0), 1);
  assert.equal(line.geometry.attributes.instanceStart.getY(0), 2);
  assert.equal(line.geometry.attributes.instanceStart.getZ(0), 3);
  assert.equal(line.geometry.attributes.instanceEnd.getX(0), 4);
  assert.equal(line.material.linewidth, 3);
  view.setLineWidth(6);
  assert.equal(line.material.linewidth, 6);
  assert.deepEqual(view.group.children[1].position.toArray(), [1, 2, 3]);
  assert.deepEqual(view.group.children[2].position.toArray(), [4, 5, 6]);
  view.sync([]);
  assert.equal(view.segmentCount, 0);
  assert.equal(view.group.children[1].visible, false);
});
