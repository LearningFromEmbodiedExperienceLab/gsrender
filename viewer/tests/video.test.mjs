import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const compile = (source, rewrite) => ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
}).outputText.replace(rewrite.from, rewrite.to);
const trajectorySource = await readFile(new URL('../src/trajectory.ts', import.meta.url), 'utf8');
const trajectoryCompiled = ts.transpileModule(trajectorySource, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
}).outputText.replaceAll(/from ['"](three(?:\/[^'"]*)?)['"]/g,
  (_, name) => 'from ' + JSON.stringify(import.meta.resolve(name)));
const trajectoryUrl = 'data:text/javascript;base64,' + Buffer.from(trajectoryCompiled).toString('base64');
const videoCompiled = compile(await readFile(new URL('../src/video.ts', import.meta.url), 'utf8'), { from: /from ['"]\.\/trajectory['"]/, to: `from ${JSON.stringify(trajectoryUrl)}` });
const {
  MAX_VIDEO_FRAMES, normalizeVideoName, pickRecorderMime, trajectoryTimeAtFrame, videoExtension, videoFrameCount,
} = await import(`data:text/javascript;base64,${Buffer.from(videoCompiled).toString('base64')}`);

test('speed 1 at 30 fps matches trajectory duration; speed 2 halves the video', () => {
  assert.equal(videoFrameCount(10, 30, 1), 300);
  assert.equal(videoFrameCount(10, 30, 2), 150);
  assert.equal(videoFrameCount(10, 24, 1), 240);
  assert.equal(videoFrameCount(0, 30, 1), 1);
  assert.equal(trajectoryTimeAtFrame(0, 30, 1, 10), 0);
  assert.equal(trajectoryTimeAtFrame(30, 30, 1, 10), 1);
  assert.equal(trajectoryTimeAtFrame(15, 30, 2, 10), 1);
  assert.equal(trajectoryTimeAtFrame(299, 30, 1, 10), 299 / 30);
});

test('rejects invalid timing and oversized clips', () => {
  assert.throws(() => videoFrameCount(10, 30, 0), /Speed/);
  assert.throws(() => videoFrameCount(10, 0, 1), /FPS/);
  assert.throws(() => videoFrameCount(MAX_VIDEO_FRAMES + 1, 1, 1), /frames/);
});

test('picks a recorder mime and names a webm or mp4 file', () => {
  assert.equal(pickRecorderMime(type => type === 'video/webm;codecs=vp8'), 'video/webm;codecs=vp8');
  assert.equal(videoExtension('video/webm;codecs=vp9'), 'webm');
  assert.equal(videoExtension('video/mp4'), 'mp4');
  assert.equal(normalizeVideoName('loop A', 'video/webm'), 'loop-A.webm');
  assert.equal(pickRecorderMime(() => false), '');
});
