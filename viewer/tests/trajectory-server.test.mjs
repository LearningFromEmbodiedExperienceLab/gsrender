import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const dir = await mkdtemp(join(tmpdir(), 'gsrender-test-'));
process.env.GSRENDER_OUTPUT = dir;
const { default: config } = await import('../vite.config.js');

let handler;
config.plugins[0].configureServer({ middlewares: { use(prefix, callback) { if (prefix === '/trajectories') handler = callback; } } });

function response() {
  return { statusCode: 200, headers: {}, body: undefined, setHeader(key, value) { this.headers[key] = value; }, end(body) { this.body = body; } };
}

async function request(url, method = 'GET') {
  const result = response();
  await handler({ url, method }, result);
  return result;
}

async function put(url, body) {
  const listeners = {};
  const req = { url, method: 'PUT', on(event, callback) { listeners[event] = callback; return req; }, destroy() {} };
  const result = response();
  const pending = handler(req, result);
  listeners.data?.(Buffer.from(body));
  listeners.end?.();
  await pending;
  return result;
}

const document = {
  version: 1, coordinateSystem: 'y-up', units: 'scene', fov: 65, near: 0.05, far: 10000,
  samples: [{ t: 0, T: [1, 2, 3], R: [0, 0, 0, 1] }],
};
const name = `test-${process.pid}-${Date.now()}.json`;

test('saves and lists trajectories in the local trajectories directory', async () => {
  const saved = await put(`/${name}`, JSON.stringify(document));
  assert.equal(saved.statusCode, 204);
  const list = await request('/');
  assert.equal(list.statusCode, 200);
  assert.ok(JSON.parse(list.body).includes(name));
  const loaded = await request(`/${name}`);
  assert.equal(loaded.statusCode, 200);
  assert.equal(JSON.parse(loaded.body).samples[0].T[0], 1);
});

test('rejects path traversal, empty names, and scanner poses', async () => {
  assert.equal((await put('/foo/bar.json', JSON.stringify(document))).statusCode, 400);
  assert.equal((await put('/.hidden.json', JSON.stringify(document))).statusCode, 400);
  assert.equal((await put(`/${name}`, JSON.stringify({ poses: [] }))).statusCode, 400);
  assert.equal((await request(`/${name}`, 'POST')).statusCode, 405);
});

test('missing trajectories are 404', async () => {
  assert.equal((await request('/missing-take.json')).statusCode, 404);
});

test.after(() => rm(dir, { recursive: true, force: true }));
