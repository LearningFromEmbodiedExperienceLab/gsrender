import * as THREE from 'three';
import * as N from 'three/tsl';
import { BlendMode, NodeMaterial, QuadMesh, WebGPURenderer } from 'three/webgpu';
import type { GaussianSplatRenderer } from 'gaussian-splat-lite';

export type ViewMode = 'rgb' | 'nearest' | 'weighted' | 'compare';
const EMPTY_DEPTH = 65504; // Largest finite half float; beyond camera.far.

/** One splat draw writes RGB, nearest depth, and alpha-composited depth. */
export class SplatDepthView {
  mode: ViewMode = 'rgb';
  readonly available: boolean;
  private target = new THREE.RenderTarget(1, 1, {
    count: 3, type: THREE.HalfFloatType, depthBuffer: false,
    minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
  });
  private display = new NodeMaterial();
  private quad = new QuadMesh(this.display);
  private minimum = N.uniform(0.5);
  private maximum = N.uniform(50);
  private confidence = N.uniform(0.05);
  private modeUniform = N.uniform(0, 'int');
  private background = N.uniform(new THREE.Color('#111820'));
  private size = new THREE.Vector2();
  private outputs;

  constructor(private renderer: WebGPURenderer, private splats: GaussianSplatRenderer) {
    const backend = renderer.backend as typeof renderer.backend & { isWebGPUBackend?: boolean; compatibilityMode?: boolean };
    this.available = backend.isWebGPUBackend === true && backend.compatibilityMode !== true;
    const material = splats.material as NodeMaterial;
    if (!this.available || !material.isNodeMaterial || !material.vertexNode) {
      this.available = false;
      return;
    }
    // Splat quads preserve clip.w across their footprint. For our perspective
    // camera, clip.w is positive camera-axis depth. Do not use positionView:
    // the library computes its own vertex positions, bypassing standard geometry.
    const originalVertex = material.vertexNode;
    const z = N.varyingProperty('float', 'viewerSplatDepth');
    material.vertexNode = N.Fn(() => {
      const clip = N.vec4(originalVertex as ReturnType<typeof N.vec4>).toVar();
      z.assign(clip.w);
      return clip;
    })();
    material.needsUpdate = true;

    this.target.textures[0].name = 'output';
    this.target.textures[1].name = 'weighted';
    this.target.textures[2].name = 'nearest';
    const over = new BlendMode(THREE.CustomBlending);
    over.blendSrc = over.blendSrcAlpha = THREE.OneFactor;
    over.blendDst = over.blendDstAlpha = THREE.OneMinusSrcAlphaFactor;
    const nearest = new BlendMode(THREE.CustomBlending);
    nearest.blendSrc = nearest.blendDst = THREE.OneFactor;
    nearest.blendEquation = nearest.blendEquationAlpha = THREE.MinEquation;
    // output.a is the fragment's final Gaussian opacity, after the renderer's
    // kernel, LOD fades and minAlpha discard. Weighted depth uses exactly the
    // same back-to-front source-over recurrence as RGB, not an opacity-only sum.
    this.outputs = N.mrt({
      output: N.output,
      weighted: N.vec4(z.mul(N.output.a), 0, 0, N.output.a),
      nearest: N.vec4(z, z, z, 1),
    })
      .setBlendMode('weighted', over)
      .setBlendMode('nearest', nearest)
      .setClearColor('output', 0x000000, 0)
      .setClearColor('weighted', 0x000000, 0)
      .setClearColor('nearest', new THREE.Color(EMPTY_DEPTH, EMPTY_DEPTH, EMPTY_DEPTH), 1);

    this.display.depthTest = this.display.depthWrite = false;
    this.display.toneMapped = false;
    this.display.fragmentNode = N.Fn(() => {
      const uv = N.uv().toVar();
      const side = uv.x.greaterThanEqual(0.5);
      N.If(this.modeUniform.equal(3), () => { uv.x.assign(uv.x.mul(2).fract()); });
      const color = N.texture(this.target.textures[0], uv);
      const weighted = N.texture(this.target.textures[1], uv);
      const nearestDepth = N.texture(this.target.textures[2], uv).r;
      const useWeighted = this.modeUniform.equal(2).or(this.modeUniform.equal(3).and(side));
      const depth = N.select(useWeighted, weighted.r.div(weighted.a.max(0.000001)), nearestDepth);
      const valid = nearestDepth.lessThan(EMPTY_DEPTH).and(weighted.a.greaterThanEqual(this.confidence));
      const fraction = depth.sub(this.minimum).div(this.maximum.sub(this.minimum).max(0.001)).clamp();
      // Near = bright, far = dark. Invalid / low-coverage pixels are purple.
      const depthColor = N.select(valid, N.vec3(N.float(1).sub(fraction)), N.vec3(0.18, 0.035, 0.23));
      const rgb = color.rgb.add(this.background.mul(N.float(1).sub(color.a)));
      return N.vec4(N.select(this.modeUniform.equal(0), rgb, depthColor), 1);
    })();
  }
  setRange(minimum: number, maximum: number, confidence: number) {
    this.minimum.value = minimum;
    this.maximum.value = Math.max(minimum + 0.01, maximum);
    this.confidence.value = confidence;
  }
  render(scene: THREE.Scene, camera: THREE.PerspectiveCamera, meshes: THREE.Group) {
    if (this.mode === 'rgb' || !this.available) {
      this.renderer.render(scene, camera);
      return;
    }
    this.modeUniform.value = { rgb: 0, nearest: 1, weighted: 2, compare: 3 }[this.mode];
    this.renderer.getDrawingBufferSize(this.size);
    const width = this.mode === 'compare' ? Math.max(1, Math.floor(this.size.x / 2)) : this.size.x;
    this.target.setSize(width, this.size.y);
    const previousTarget = this.renderer.getRenderTarget();
    const previousMrt = this.renderer.getMRT();
    const background = scene.background;
    const meshesVisible = meshes.visible;
    // Depth is exclusively from splats. Mesh visibility is restored for RGB.
    try {
      meshes.visible = false;
      scene.background = null;
      this.renderer.setRenderTarget(this.target);
      this.renderer.setMRT(this.outputs!);
      this.renderer.render(scene, camera);
      this.renderer.setMRT(null);
      this.renderer.setRenderTarget(previousTarget);
      this.quad.render(this.renderer);
    } finally {
      meshes.visible = meshesVisible;
      scene.background = background;
      this.renderer.setMRT(previousMrt);
      this.renderer.setRenderTarget(previousTarget);
    }
  }
  dispose() { this.target.dispose(); this.display.dispose(); }
}
