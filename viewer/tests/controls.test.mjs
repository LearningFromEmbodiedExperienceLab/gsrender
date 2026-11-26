import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import { PerspectiveCamera } from 'three';
const source = await readFile(new URL('../src/controls.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText.replace(/from ['"]three['"]/, `from ${JSON.stringify(import.meta.resolve('three'))}`);
const { FlyControls } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
function setup() {
  globalThis.window = new EventTarget();
  globalThis.document = new EventTarget();
  globalThis.HTMLInputElement = class {};
  globalThis.HTMLSelectElement = class {};
  globalThis.HTMLButtonElement = class {};
  const canvas = new EventTarget();
  const camera = new PerspectiveCamera(); camera.updateMatrixWorld(true);
  const controls = new FlyControls(camera, canvas, () => {}); controls.enabled = true;
  const key = (type, code) => { const e = new Event(type); Object.defineProperty(e, 'code', { value: code }); window.dispatchEvent(e); };
  return { camera, controls, key };
}
test('W moves forward; diagonal movement keeps the same speed', () => {
  const { camera, controls, key } = setup();
  key('keydown', 'KeyW'); controls.update(0.05);
  assert.ok(Math.abs(camera.position.z + 0.25) < 1e-9);
  camera.position.set(0, 0, 0); key('keydown', 'KeyD'); controls.update(0.05);
  assert.ok(camera.position.x > 0 && camera.position.z < 0);
  assert.ok(Math.abs(camera.position.length() - 0.25) < 1e-9);
});
test('Q/E use world up and Shift boosts speed fourfold', () => {
  const { camera, controls, key } = setup();
  key('keydown', 'KeyE'); key('keydown', 'ShiftLeft'); controls.update(0.05);
  assert.equal(camera.position.y, 1);
  key('keyup', 'KeyE'); key('keyup', 'ShiftLeft'); key('keydown', 'KeyQ'); controls.update(0.05);
  assert.equal(camera.position.y, 0.75);
});
test('blur and pointer unlock clear held keys; large time steps are capped', () => {
  const { camera, controls, key } = setup();
  key('keydown', 'KeyW'); controls.update(10); assert.equal(camera.position.z, -0.25);
  window.dispatchEvent(new Event('blur')); controls.update(0.05); assert.equal(camera.position.z, -0.25);
  key('keydown', 'KeyW'); document.dispatchEvent(new Event('pointerlockchange'));
  controls.update(0.05); assert.equal(camera.position.z, -0.25);
});
test('disabled controls do not move the camera', () => {
  const { camera, controls, key } = setup(); controls.enabled = false;
  key('keydown', 'KeyW'); controls.update(0.05); assert.equal(camera.position.length(), 0);
});
