import { defineConfig } from 'vite';
import { createReadStream } from 'node:fs';
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { tmpdir } from 'node:os';
import { promisify } from 'node:util';

const sceneManifest = path.resolve(process.env.GSRENDER_SCENE || 'scene.json');
const sceneRoot = path.dirname(sceneManifest);
const outputRoot = path.resolve(process.env.GSRENDER_OUTPUT || path.join(sceneRoot, 'captures'));
const trajectoryRoot = path.join(outputRoot, 'trajectories');
const videoRoot = path.join(outputRoot, 'videos');
const meshRoot = path.join(outputRoot, 'terrain');
const run = promisify(execFile);
const TRAJECTORY_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*\.json$/;
const VIDEO_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*\.(webm|mp4)$/;
const TERRAIN_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/;
const TRAJECTORY_BYTES = 8 * 1024 * 1024;
const VIDEO_BYTES = 512 * 1024 * 1024;

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', chunk => {
      size += chunk.length;
      if (size > limit) {
        reject(Object.assign(new Error('Too large'), { statusCode: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function send(res, method, body, type, status = 200) {
  const payload = typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body);
  res.statusCode = status;
  res.setHeader('Content-Type', type);
  res.setHeader('Content-Length', Buffer.byteLength(payload));
  res.end(method === 'HEAD' ? undefined : payload);
}

function localScene(server) {
  server.middlewares.use('/scene', async (req, res) => {
    try {
      const relative = decodeURIComponent(new URL(req.url, 'http://localhost').pathname).replace(/^\/+/, '');
      const root = await realpath(sceneRoot);
      const file = await realpath(relative === 'scene.json' ? sceneManifest : path.resolve(root, relative));
      if (!file.startsWith(root + path.sep)) { res.statusCode = 403; res.end(); return; }
      if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; res.end(); return; }
      const info = await stat(file);
      if (!info.isFile()) throw new Error('Not a file');
      res.setHeader('Content-Type', /\.(json|lcc2)$/.test(file) ? 'application/json' : 'application/octet-stream');
      res.setHeader('Content-Length', info.size);
      if (req.method === 'HEAD') res.end();
      else createReadStream(file).on('error', () => res.destroy()).pipe(res);
    } catch { res.statusCode = 404; res.end('Scene file not found'); }
  });
}

function localTrajectories(server) {
  server.middlewares.use('/trajectories', async (req, res) => {
    const relative = decodeURIComponent(new URL(req.url, 'http://localhost').pathname).replace(/^\/+/, '');
    try {
      // Read PUT bodies before any await so the request stream is not dropped.
      const incoming = req.method === 'PUT' ? JSON.parse((await readBody(req, TRAJECTORY_BYTES)).toString('utf8')) : null;
      await mkdir(trajectoryRoot, { recursive: true });
      const root = await realpath(trajectoryRoot);
      if (!relative) {
        if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; res.end(); return; }
        send(res, req.method, (await readdir(root)).filter(name => TRAJECTORY_NAME.test(name)).sort(), 'application/json');
        return;
      }
      if (!TRAJECTORY_NAME.test(relative)) { res.statusCode = 400; res.end('Invalid trajectory name'); return; }
      const file = path.join(root, relative);
      if (!file.startsWith(root + path.sep)) { res.statusCode = 403; res.end(); return; }
      if (req.method === 'PUT') {
        if (incoming?.coordinateSystem !== 'y-up' || incoming?.units !== 'scene' || !Array.isArray(incoming.samples) || incoming.samples.length === 0) {
          res.statusCode = 400; res.end('Not a viewer trajectory'); return;
        }
        await writeFile(file, `${JSON.stringify(incoming, null, 2)}\n`);
        res.statusCode = 204; res.end();
        return;
      }
      if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; res.end(); return; }
      const resolved = await realpath(file);
      if (!resolved.startsWith(root + path.sep) || resolved === root) { res.statusCode = 403; res.end(); return; }
      const info = await stat(resolved);
      if (!info.isFile()) throw new Error('Not a file');
      send(res, req.method, await readFile(resolved), 'application/json');
    } catch (error) {
      res.statusCode = error.statusCode || (error instanceof SyntaxError ? 400 : 404);
      res.end(error.statusCode === 413 ? 'Trajectory too large' : 'Trajectory not found');
    }
  });
}

function localVideos(server) {
  server.middlewares.use('/videos', async (req, res) => {
    const relative = decodeURIComponent(new URL(req.url, 'http://localhost').pathname).replace(/^\/+/, '');
    try {
      const incoming = req.method === 'PUT' ? await readBody(req, VIDEO_BYTES) : null;
      await mkdir(videoRoot, { recursive: true });
      const root = await realpath(videoRoot);
      if (!relative) {
        if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; res.end(); return; }
        send(res, req.method, (await readdir(root)).filter(name => VIDEO_NAME.test(name)).sort(), 'application/json');
        return;
      }
      if (!VIDEO_NAME.test(relative)) { res.statusCode = 400; res.end('Invalid video name'); return; }
      const file = path.join(root, relative);
      if (!file.startsWith(root + path.sep)) { res.statusCode = 403; res.end(); return; }
      if (req.method === 'PUT') {
        if (!incoming?.length) { res.statusCode = 400; res.end('Empty video'); return; }
        await writeFile(file, incoming);
        res.statusCode = 204; res.end();
        return;
      }
      if (!['GET', 'HEAD'].includes(req.method)) { res.statusCode = 405; res.end(); return; }
      const resolved = await realpath(file);
      if (!resolved.startsWith(root + path.sep) || resolved === root) { res.statusCode = 403; res.end(); return; }
      const info = await stat(resolved);
      if (!info.isFile()) throw new Error('Not a file');
      send(res, req.method, await readFile(resolved), relative.endsWith('.mp4') ? 'video/mp4' : 'video/webm');
    } catch (error) {
      res.statusCode = error.statusCode || 404;
      res.end(error.statusCode === 413 ? 'Video too large' : 'Video not found');
    }
  });
}

function localTerrain(server) {
  server.middlewares.use('/terrain', async (req, res) => {
    if (req.method !== 'POST') { res.statusCode = 405; res.end(); return; }
    let temp;
    try {
      const { name, trajectory, radius, above, edge, speckMin } = JSON.parse(await readBody(req, TRAJECTORY_BYTES));
      if (typeof name !== 'string' || !TERRAIN_NAME.test(name)) throw new Error('Invalid terrain name');
      if (![radius, above, edge, speckMin].every(Number.isFinite) || !Number.isInteger(speckMin)) {
        throw new Error('Invalid terrain filter settings');
      }
      await mkdir(meshRoot, { recursive: true });
      const output = path.join(meshRoot, name);
      // Reserve a new export directory so reruns cannot overwrite existing terrain.
      if (await stat(output).then(() => true, error => {
        if (error.code !== 'ENOENT') throw error;
        return false;
      })) throw new Error('A terrain export already uses this name');
      temp = await mkdtemp(path.join(tmpdir(), 'gsrender-terrain-'));
      const file = path.join(temp, 'trajectory.json');
      await writeFile(file, JSON.stringify(trajectory));
      await run(process.env.GSRENDER_BIN || 'gsrender', [
        'terrain', '--scene', sceneManifest, '--trajectory', file, '--out', path.join(temp, 'terrain'),
        '--radius', String(radius), '--above', String(above), '--edge', String(edge),
        '--speck-min', String(speckMin),
      ]);
      await mkdir(output);
      try {
        for (const filename of ['terrain.ply', 'terrain.json']) {
          await writeFile(path.join(output, filename), await readFile(path.join(temp, 'terrain', filename)), { flag: 'wx' });
        }
      } catch (error) {
        await rm(output, { recursive: true, force: true });
        throw error;
      }
      send(res, req.method, { directory: output }, 'application/json', 201);
    } catch (error) {
      res.statusCode = error.statusCode || 400;
      res.end(error.stderr?.trim().split('\n').at(-1) || error.message);
    } finally {
      if (temp) await rm(temp, { recursive: true, force: true });
    }
  });
}

function configureLocal(server) {
  localScene(server);
  localTrajectories(server);
  localVideos(server);
  localTerrain(server);
}

export default defineConfig({
  plugins: [{ name: 'local-scene', configureServer: configureLocal, configurePreviewServer: configureLocal }],
  resolve: { dedupe: ['three'] },
  optimizeDeps: { exclude: ['gaussian-splat-lite', 'three'] },
  server: { port: 5173, strictPort: true },
  build: { target: 'es2022' },
});
