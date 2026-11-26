import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source = await readFile(new URL('../src/gpu.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText
  .replace(/from ['"]three\/webgpu['"]/, `from ${JSON.stringify(import.meta.resolve('three/webgpu'))}`);
const { requestCoreDevice } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
function adapter() {
  const features = new Set(['core-features-and-limits', 'indirect-first-instance']);
  const device = { features, limits: { maxStorageBufferBindingSize: 134217728 }, lost: new Promise(() => {}), destroy() { this.destroyed = true; } };
  return { info: { description: 'NVIDIA RTX test adapter' }, features, device,
    async requestDevice(options) { this.descriptor = options; return device; } };
}
test('requests a high-performance core device and enables its supported features', async () => {
  const a = adapter(); const calls = []; const log = [];
  const result = await requestCoreDevice({ async requestAdapter(options) { calls.push(options); return a; } }, message => log.push(message));
  assert.deepEqual(calls, [{ featureLevel: 'core', powerPreference: 'high-performance' }]);
  assert.equal(result.device, a.device); assert.equal(result.name, a.info.description);
  assert.deepEqual(a.descriptor.requiredFeatures, [...a.features]);
  assert.ok(log.some(line => line.includes('Device created')));
});
test('retries browser-default core selection if high-performance returns null', async () => {
  const a = adapter(); const calls = []; const log = [];
  const result = await requestCoreDevice({ async requestAdapter(options) { calls.push(options); return calls.length === 1 ? null : a; } }, message => log.push(message));
  assert.equal(result.device, a.device);
  assert.deepEqual(calls[1], { featureLevel: 'core' });
  assert.ok(log.some(line => line.includes('no adapter returned')));
});
test('records failures and returns null when neither core request succeeds', async () => {
  const log = []; let calls = 0;
  const result = await requestCoreDevice({ async requestAdapter() { calls++; if (calls === 1) throw new Error('driver refused'); return null; } }, message => log.push(message));
  assert.equal(result, null); assert.equal(calls, 2);
  assert.ok(log.some(line => line.includes('driver refused')));
  assert.ok(log.some(line => line.includes('browser default: no adapter')));
});
test('cleans up non-core devices and tries another adapter', async () => {
  const unsupported = adapter(); unsupported.device.features = new Set();
  const supported = adapter(); let calls = 0;
  const result = await requestCoreDevice({ async requestAdapter() { return ++calls === 1 ? unsupported : supported; } }, () => {});
  assert.equal(unsupported.device.destroyed, true);
  assert.equal(result.device, supported.device);
});
test('device-creation errors do not prevent trying the second core request', async () => {
  const rejected = adapter(); rejected.requestDevice = async () => { throw new Error('device allocation failed'); };
  const supported = adapter(); const log = []; let calls = 0;
  const result = await requestCoreDevice({ async requestAdapter() { return ++calls === 1 ? rejected : supported; } }, message => log.push(message));
  assert.equal(result.device, supported.device);
  assert.ok(log.some(line => line.includes('device allocation failed')));
});
