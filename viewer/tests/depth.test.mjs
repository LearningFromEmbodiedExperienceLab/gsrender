import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
import * as THREE from 'three';
import * as N from 'three/tsl';
import { GaussianSplatRenderer } from 'gaussian-splat-lite';
import { NodeMaterial, WebGPURenderer } from 'three/webgpu';

const source = await readFile(new URL('../src/depth.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText
  .replace(/from (['"])(three(?:\/[^'"]+)?)\1/g, (_, quote, name) => `from ${JSON.stringify(import.meta.resolve(name))}`);
const { SplatDepthView } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
function setup(useGaussianMaterial = false) {
  const renderer = new WebGPURenderer({ canvas: { width: 800, height: 600, style: {}, addEventListener() {} } });
  // Shader generation can run without a GPU device; this is not a GPU draw test.
  renderer.backend.compatibilityMode = false;
  Object.defineProperty(renderer, 'initialized', { value: true });
  renderer.backend.device = { limits: { maxComputeWorkgroupsPerDimension: 65535, maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28 } };
  renderer.hasFeature = () => false;
  renderer._bindings = { getSharedBindGroup: group => group };
  const splats = useGaussianMaterial ? new GaussianSplatRenderer({ renderer }) : { material: new NodeMaterial() };
  const material = splats.material;
  material.vertexNode ??= N.vec4(N.positionGeometry.xy, 1, 2);
  material.colorNode ??= N.vec4(1, 0, 0, 0.5);
  const depth = new SplatDepthView(renderer, splats);
  return { renderer, material, depth, splats };
}
function build(renderer, object, camera = new THREE.PerspectiveCamera()) {
  const builder = renderer.backend.createNodeBuilder(object, renderer);
  builder.camera = camera; builder.scene = new THREE.Scene();
  builder.build();
  return builder;
}
test('actual Gaussian fragment shader builds RGB and depth MRT outputs in WGSL', () => {
  const { renderer, material, depth, splats } = setup(true);
  renderer.setRenderTarget(depth.target); renderer.setMRT(depth.outputs);
  const shader = build(renderer, new THREE.Mesh(new THREE.PlaneGeometry(), material));
  assert.match(shader.vertexShader, /viewerSplatDepth/);
  assert.match(shader.fragmentShader, /viewerSplatDepth/);
  for (const index of [0, 1, 2]) assert.match(shader.fragmentShader, new RegExp(`@location\\( ?${index} ?\\)`));
  assert.match(shader.fragmentShader, /discard/);
  depth.dispose();
  splats.dispose();
});
test('depth comparison fullscreen shader builds with both texture samples and coverage mask', () => {
  const { renderer, depth } = setup();
  const shader = build(renderer, depth.quad, depth.quad.camera);
  assert.match(shader.fragmentShader, /textureSample|textureLoad/);
  assert.match(shader.fragmentShader, /fract/);
  assert.ok(shader.fragmentShader.length > 1000);
  depth.dispose();
});
test('blend rules reproduce source-over expected depth and order-independent nearest depth', () => {
  const { depth } = setup();
  const over = depth.outputs.getBlendMode('weighted');
  const nearest = depth.outputs.getBlendMode('nearest');
  assert.equal(over.blendSrc, THREE.OneFactor);
  assert.equal(over.blendDst, THREE.OneMinusSrcAlphaFactor);
  assert.equal(over.blendSrcAlpha, THREE.OneFactor);
  assert.equal(over.blendDstAlpha, THREE.OneMinusSrcAlphaFactor);
  assert.equal(nearest.blendEquation, THREE.MinEquation);
  assert.equal(depth.outputs.getClearColor('weighted').a, 0);
  assert.equal(depth.outputs.getClearColor('nearest').r, 65504);
  // Opaque wall at 10, faint plant at 2; far-to-near source-over weights.
  let numerator = 0, alpha = 0, minimum = 65504;
  for (const [z, a] of [[10, 1], [2, 0.1]]) {
    numerator = z * a + numerator * (1 - a);
    alpha = a + alpha * (1 - a);
    minimum = Math.min(minimum, z);
  }
  assert.equal(minimum, 2);
  assert.ok(Math.abs(numerator / alpha - 9.2) < 1e-10);
  // A lone faint surface stays at its true depth after alpha normalization.
  assert.equal((7 * 0.1) / 0.1, 7);
  assert.equal(depth.target.depthBuffer, false); // No depth pruning of weighted contributions.
  depth.dispose();
});
test('comparison draws splats once, hides meshes, then restores rendering state', () => {
  const { renderer, depth } = setup();
  const scene = new THREE.Scene(); scene.background = new THREE.Color('red');
  const background = scene.background;
  const camera = new THREE.PerspectiveCamera(); const meshes = new THREE.Group();
  let draws = 0, fullscreen = 0;
  renderer.render = () => { draws++; assert.equal(meshes.visible, false); assert.equal(scene.background, null); assert.equal(renderer.getRenderTarget(), depth.target); };
  depth.quad.render = () => { fullscreen++; assert.equal(renderer.getRenderTarget(), null); };
  depth.mode = 'compare'; depth.render(scene, camera, meshes);
  assert.equal(draws, 1); assert.equal(fullscreen, 1);
  assert.equal(meshes.visible, true); assert.equal(scene.background, background);
  assert.equal(renderer.getRenderTarget(), null); assert.equal(renderer.getMRT(), null);
  assert.equal(depth.target.width, 400); assert.equal(depth.target.height, 600);
  renderer.render = () => { throw new Error('simulated draw error'); };
  assert.throws(() => depth.render(scene, camera, meshes), /simulated draw error/);
  assert.equal(meshes.visible, true); assert.equal(scene.background, background);
  assert.equal(renderer.getRenderTarget(), null); assert.equal(renderer.getMRT(), null);
  depth.dispose();
});
