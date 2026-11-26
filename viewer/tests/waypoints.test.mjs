import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { PerspectiveCamera } from 'three';

const trajectorySource = await readFile(new URL('../src/trajectory.ts', import.meta.url), 'utf8');
const waypointSource = await readFile(new URL('../src/waypoints.ts', import.meta.url), 'utf8');
const transpile = (source) => ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
}).outputText.replaceAll(
  /from ['"](three(?:\/[^'"]*)?|\.\/trajectory)['"]/g,
  (_match, spec) => `from ${JSON.stringify(spec === './trajectory' ? trajectoryUrl : import.meta.resolve(spec))}`,
);
const trajectoryUrl = `data:text/javascript;base64,${Buffer.from(transpile(trajectorySource).replaceAll(
  /from ['"](three(?:\/[^'"]*)?)['"]/g,
  (_match, spec) => `from ${JSON.stringify(import.meta.resolve(spec))}`,
)).toString('base64')}`;
const { eyeAboveSurface, samplesFromWaypoints } = await import(`data:text/javascript;base64,${Buffer.from(transpile(waypointSource)).toString('base64')}`);

test('eye sits along the normal that faces the camera', () => {
  const above = eyeAboveSurface([0, 0, 0], [0, 1, 0], [0, -1, 0], 1.6);
  assert.deepEqual(above.map(value => Math.round(value * 10) / 10), [0, 1.6, 0]);
  const flipped = eyeAboveSurface([0, 0, 0], [0, -1, 0], [0, -1, 0], 2);
  assert.ok(flipped[1] > 0);
});

test('waypoint times follow distance over speed and the first pose looks at the next', () => {
  const samples = samplesFromWaypoints([[0, 1, 0], [10, 1, 0]], 5);
  assert.equal(samples.length, 2);
  assert.equal(samples[0].t, 0);
  assert.equal(samples[1].t, 2);
  const camera = new PerspectiveCamera();
  camera.position.set(0, 1, 0);
  camera.up.set(0, 1, 0);
  camera.lookAt(10, 1, 0);
  const [x, y, z, w] = samples[0].R;
  assert.ok(Math.abs(x - camera.quaternion.x) < 1e-6);
  assert.ok(Math.abs(y - camera.quaternion.y) < 1e-6);
  assert.ok(Math.abs(z - camera.quaternion.z) < 1e-6);
  assert.ok(Math.abs(w - camera.quaternion.w) < 1e-6);
});
