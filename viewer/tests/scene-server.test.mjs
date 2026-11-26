import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const root = await mkdtemp(join(tmpdir(), 'gsrender-scene-test-'));
test.after(() => rm(root, { recursive: true, force: true }));
await mkdir(join(root, 'assets'));
await writeFile(join(root, 'assets', 'chunk.sog'), 'fixture');
await writeFile(join(root, 'scan.json'), JSON.stringify({ cloud: 'assets/scan.lcc2' }));
await writeFile(join(root, 'assets', 'scan.lcc2'), '{}');
process.env.GSRENDER_SCENE = join(root, 'scan.json');
const { default: config } = await import('../vite.config.js');
let handler;
config.plugins[0].configureServer({ middlewares: { use(prefix, callback) { if (prefix === '/scene') handler = callback; } } });
async function request(url, method = 'HEAD') {
  const response = { statusCode: 200, headers: {}, setHeader(key, value) { this.headers[key] = value; }, end() {} };
  await handler({ url, method }, response);
  return response;
}
test('serves the chosen manifest and keeps relative cloud asset paths', async () => {
  const manifest = await request('/scene.json');
  assert.equal(manifest.statusCode, 200);
  assert.equal(manifest.headers['Content-Type'], 'application/json');
  const chunk = await request('/assets/chunk.sog');
  assert.equal(chunk.statusCode, 200);
  assert.equal(chunk.headers['Content-Length'], 7);
});
test('rejects missing assets, paths outside the bundle, and uploads', async () => {
  assert.equal((await request('/missing.sog')).statusCode, 404);
  assert.ok([403, 404].includes((await request('/%2e%2e%2fREADME.md')).statusCode));
  assert.equal((await request('/assets/chunk.sog', 'POST')).statusCode, 405);
});
