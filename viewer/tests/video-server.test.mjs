import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const dir = await mkdtemp(join(tmpdir(), 'gsrender-test-'));
process.env.GSRENDER_OUTPUT = dir;
const { default: config } = await import('../vite.config.js');

let handler;
config.plugins[0].configureServer({ middlewares: { use(prefix, callback) { if (prefix === '/videos') handler = callback; } } });

function response() {
  return { statusCode: 200, headers: {}, body: undefined, setHeader(key, value) { this.headers[key] = value; }, end(body) { this.body = body; } };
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

async function request(url, method = 'GET') {
  const result = response();
  await handler({ url, method }, result);
  return result;
}

const name = `test-${process.pid}-${Date.now()}.webm`;

test('saves RGB video files in the local videos directory', async () => {
  const payload = Buffer.from('webm-test');
  assert.equal((await put(`/${name}`, payload)).statusCode, 204);
  const list = await request('/');
  assert.ok(JSON.parse(list.body).includes(name));
  const loaded = await request(`/${name}`);
  assert.equal(loaded.statusCode, 200);
  assert.equal(loaded.headers['Content-Type'], 'video/webm');
  assert.equal(Buffer.from(loaded.body).toString(), 'webm-test');
});

test('rejects empty bodies and nested video paths', async () => {
  assert.equal((await put('/nested/clip.webm', Buffer.from('x'))).statusCode, 400);
  assert.equal((await put('/clip.json', Buffer.from('x'))).statusCode, 400);
  assert.equal((await put(`/${name}`, Buffer.alloc(0))).statusCode, 400);
});

test.after(() => rm(dir, { recursive: true, force: true }));
