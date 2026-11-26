import { BufferAttribute, BufferGeometry, DoubleSide, Float32BufferAttribute, Group, Matrix4, Mesh, MeshNormalMaterial, Raycaster, Vector3, type Intersection } from 'three';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { WireframeGeometry2 } from 'three/addons/lines/WireframeGeometry2.js';
import { Wireframe } from 'three/addons/lines/webgpu/Wireframe.js';
import { Line2NodeMaterial } from 'three/webgpu';
import { aabbHitsTube, buildTube, trianglesInTube, viewerPointToMeshLocal, type Vec3 } from './meshTube';
import { clusterDecimate, componentKeep } from './meshSpecks';

type Chunk = {
  mesh: Mesh;
  geometry: BufferGeometry;
  originalIndex: BufferAttribute | null;
  wire: Wireframe | null;
  shown: boolean;
  geometryVersion: number;
  wireVersion: number;
};

type PathSample = { T: readonly [number, number, number] };

/** Supporting PLY surfaces share the splats' native Z-up coordinates. */
export class SceneMeshes {
  readonly group = new Group();
  private loader = new PLYLoader();
  private wireMaterial = new Line2NodeMaterial({
    color: 0x62f0cf, linewidth: 3, depthTest: false, depthWrite: false, transparent: true,
  });
  private solid = new MeshNormalMaterial({ side: DoubleSide, flatShading: true, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
  private wireframe = true;
  private lineWidth = 3;
  private wireTask = 0;
  private pending: string[];
  private total = 0;
  private loaded = 0;
  private loading = false;
  private loadTask: Promise<void> | null = null;
  private chunks: Chunk[] = [];
  private cropped = false;
  private previewGeneration = 0;
  private tubeSelection: Uint32Array[] | null = null;
  private speckMin = 0;
  private above = Infinity;
  private edge = 0;
  private pathLocal: Vec3[] | null = null;
  private processed: Mesh | null = null;
  private processedWire: Wireframe | null = null;
  private cropRadius = 0;
  private cropSummary = '';
  private triangleTotal = 0;

  constructor(private status: HTMLElement, files: string[], private worldFromSource: Matrix4) {
    this.pending = [...files];
    this.total = files.length;
    this.group.visible = false;
  }

  get tubeActive() { return this.cropped; }
  get filteredRadius() { return this.cropRadius; }
  get filteredSpeckMin() { return this.speckMin; }
  get filteredAbove() { return this.above; }
  get filteredEdge() { return this.edge; }

  setVisible(visible: boolean) {
    this.group.visible = visible;
    if (visible) {
      return this.ensureLoaded().then(() => {
        if (this.group.visible && this.wireframe) return this.ensureWires();
      });
    } else this.status.textContent = this.cropped
      ? `Tube preview hidden${this.loaded ? ` · ${this.loaded} chunks cached` : ''}.`
      : `Meshes hidden${this.loaded ? ` · ${this.loaded} cached` : ''}.`;
  }

  setWireframe(enabled: boolean) {
    this.wireframe = enabled;
    if (this.processed && this.processedWire && this.edge > 0 && this.cropped) {
      this.processed.visible = !enabled;
      this.processedWire.visible = enabled;
      this.syncAllVisibility();
      return;
    }
    this.applyMaterials();
    if (enabled) void this.ensureWires();
  }

  setLineWidth(pixels: number) {
    if (!(pixels > 0) || !Number.isFinite(pixels)) return;
    this.lineWidth = pixels;
    this.wireMaterial.linewidth = pixels;
  }

  /** Load the triangle chunks so a click can hit the original surface. */
  prepareForPicking() {
    this.group.visible = true;
    return this.ensureLoaded().then(() => this.chunks.length > 0);
  }

  /**
   * Closest hit on the original triangle chunks, in world space.
   * Ignores wireframe overlays and a tube-preview crop.
   */
  pick(raycaster: Raycaster): { point: [number, number, number]; normal: [number, number, number] } | null {
    this.group.updateWorldMatrix(true, true);
    const hits: { distance: number; point: Vector3; normal: Vector3 }[] = [];
    for (const chunk of this.chunks) {
      const geometry = chunk.geometry;
      const displayed = geometry.index;
      const restore = chunk.originalIndex && displayed !== chunk.originalIndex;
      const sphere = geometry.boundingSphere;
      if (restore) {
        geometry.setIndex(chunk.originalIndex);
        geometry.boundingSphere = null;
      }
      const found: Intersection[] = [];
      chunk.mesh.raycast(raycaster, found);
      if (restore) {
        geometry.setIndex(displayed);
        geometry.boundingSphere = sphere;
      }
      for (const hit of found) {
        if (!hit.face) continue;
        hits.push({
          distance: hit.distance,
          point: hit.point,
          normal: hit.face.normal.clone().transformDirection(chunk.mesh.matrixWorld),
        });
      }
    }
    hits.sort((a, b) => a.distance - b.distance);
    const closest = hits[0];
    if (!closest) return null;
    return {
      point: [closest.point.x, closest.point.y, closest.point.z],
      normal: [closest.normal.x, closest.normal.y, closest.normal.z],
    };
  }

  /** Load every chunk, then keep triangles that lie inside the trajectory tube. */
  async previewTube(samples: readonly PathSample[], radius: number, minTriangles = 0, above = radius, edge = 0) {
    if (samples.length < 2) throw new Error('Load or record a trajectory first');
    const generation = ++this.previewGeneration;
    this.group.visible = true;
    this.status.textContent = 'Loading mesh chunks…';
    await this.ensureLoaded();
    if (generation !== this.previewGeneration) return;
    const local: Vec3[] = samples.map(sample => viewerPointToMeshLocal(sample.T));
    this.pathLocal = local;
    this.above = Math.min(Math.max(0, above), radius);
    this.edge = Math.max(0, edge);
    this.cropRadius = radius;
    this.speckMin = minTriangles;
    await this.reselect();
  }

  private async reselect() {
    if (!this.pathLocal) return;
    const generation = this.previewGeneration;
    const tube = buildTube(this.pathLocal, this.cropRadius);
    const selected: Uint32Array[] = [];
    let total = 0;
    for (let index = 0; index < this.chunks.length; index++) {
      if (generation !== this.previewGeneration) return;
      const chunk = this.chunks[index];
      if (!chunk.geometry.boundingBox) chunk.geometry.computeBoundingBox();
      const box = chunk.geometry.boundingBox;
      total += chunk.originalIndex ? chunk.originalIndex.count / 3 : chunk.geometry.getAttribute('position').count / 3;
      const hit = !!box && aabbHitsTube(
        tube,
        [box.min.x, box.min.y, box.min.z],
        [box.max.x, box.max.y, box.max.z],
      );
      selected.push(hit ? this.keptTriangles(chunk, tube, this.above) : new Uint32Array(0));
      if ((index & 3) === 3) {
        this.status.textContent = `Tube ${this.cropRadius.toFixed(1)} m · ${index + 1}/${this.chunks.length} chunks…`;
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }
    if (generation !== this.previewGeneration) return;
    this.tubeSelection = selected;
    this.triangleTotal = total;
    await this.applyCrop();
  }

  /** Re-apply the speck filter to the current tube crop. `0` keeps every tube triangle. */
  async setAbove(above: number) {
    if (!this.pathLocal) return;
    this.above = Math.min(Math.max(0, above), this.cropRadius);
    await this.reselect();
  }

  async setEdge(edge: number) {
    if (!this.tubeSelection) return;
    this.edge = Math.max(0, edge);
    await this.applyCrop();
  }

  async setSpeckFilter(minTriangles: number) {
    if (!this.tubeSelection) return;
    this.speckMin = minTriangles;
    await this.applyCrop();
  }

  clearTube() {
    this.previewGeneration++;
    this.cropped = false;
    this.tubeSelection = null;
    this.pathLocal = null;
    this.cropSummary = '';
    this.hideProcessed();
    for (const chunk of this.chunks) {
      chunk.shown = true;
      if (chunk.geometry.index !== chunk.originalIndex) {
        chunk.geometry.setIndex(chunk.originalIndex);
        chunk.geometry.computeBoundingSphere();
        chunk.geometryVersion++;
      }
      this.syncChunkVisibility(chunk);
    }
    this.applyMaterials();
    if (this.wireframe && this.group.visible) void this.ensureWires();
    if (!this.group.visible) {
      this.status.textContent = `Meshes hidden${this.loaded ? ` · ${this.loaded} cached` : ''}.`;
      return;
    }
    this.status.textContent = this.total
      ? `${this.loaded}/${this.total} meshes loaded.`
      : 'No supporting PLY meshes found.';
  }

  private async applyCrop() {
    if (!this.tubeSelection) return;
    const minTriangles = this.speckMin;
    let selected = this.tubeSelection;
    let dropped = 0;
    if (minTriangles > 1) {
      this.status.textContent = 'Removing isolated pieces…';
      await new Promise(resolve => setTimeout(resolve, 0));
      const listed: { chunk: number; id: number }[] = [];
      const keys: [string, string, string][] = [];
      for (let chunkIndex = 0; chunkIndex < this.chunks.length; chunkIndex++) {
        const ids = this.tubeSelection[chunkIndex];
        const position = this.chunks[chunkIndex].geometry.getAttribute('position').array;
        const source = this.chunks[chunkIndex].originalIndex?.array;
        for (let i = 0; i < ids.length; i++) {
          const triangle = ids[i];
          const corners = [0, 1, 2].map(corner => {
            const vertex = source ? source[triangle * 3 + corner] : triangle * 3 + corner;
            const offset = vertex * 3;
            return vertexKey(Number(position[offset]), Number(position[offset + 1]), Number(position[offset + 2]));
          });
          listed.push({ chunk: chunkIndex, id: triangle });
          keys.push([corners[0], corners[1], corners[2]]);
        }
      }
      const keep = componentKeep(keys, minTriangles);
      const grouped = this.tubeSelection.map(() => [] as number[]);
      for (let index = 0; index < listed.length; index++) {
        if (keep[index]) grouped[listed[index].chunk].push(listed[index].id);
        else dropped++;
      }
      selected = grouped.map(ids => Uint32Array.from(ids));
    }
    let kept = 0;
    for (let index = 0; index < this.chunks.length; index++) {
      const chunk = this.chunks[index];
      const triangleCount = chunk.originalIndex ? chunk.originalIndex.count / 3 : chunk.geometry.getAttribute('position').count / 3;
      this.showTriangles(chunk, selected[index], triangleCount);
      kept += selected[index].length;
    }
    this.cropped = true;
    this.applyMaterials();
    const simplified = this.edge > 0 ? this.decimateSelection(selected) : null;
    if (simplified) this.showProcessed(simplified.positions, simplified.faces);
    else this.hideProcessed();
    const speck = minTriangles > 1 ? ` · dropped ${dropped.toLocaleString()} specks under ${minTriangles} tris` : '';
    const edgeNote = simplified ? ` · edge ${this.edge.toFixed(2)} m → ${simplified.faces.length / 3} tris` : '';
    this.cropSummary = `Tube ${this.cropRadius.toFixed(1)} m · above ${this.above.toFixed(1)} m · ${kept.toLocaleString()} / ${this.triangleTotal.toLocaleString()} tris${speck}${edgeNote}`;
    this.syncAllVisibility();
    if (this.processedWire?.visible || this.processed?.visible) this.status.textContent = this.cropSummary;
    else if (this.wireframe) await this.ensureWires(this.cropSummary);
    else this.status.textContent = this.cropSummary;
  }

  private decimateSelection(selected: Uint32Array[]) {
    let triangles = 0;
    for (const ids of selected) triangles += ids.length;
    const positions = new Float32Array(triangles * 9);
    const faces = new Uint32Array(triangles * 3);
    let write = 0;
    for (let chunkIndex = 0; chunkIndex < selected.length; chunkIndex++) {
      const position = this.chunks[chunkIndex].geometry.getAttribute('position').array;
      const source = this.chunks[chunkIndex].originalIndex?.array;
      for (const triangle of selected[chunkIndex]) {
        for (let corner = 0; corner < 3; corner++) {
          const vertex = source ? source[triangle * 3 + corner] : triangle * 3 + corner;
          const offset = vertex * 3;
          positions[write * 3] = Number(position[offset]);
          positions[write * 3 + 1] = Number(position[offset + 1]);
          positions[write * 3 + 2] = Number(position[offset + 2]);
          faces[write] = write;
          write++;
        }
      }
    }
    return clusterDecimate(positions, faces, this.edge);
  }

  private showProcessed(positions: Float32Array, faces: Uint32Array) {
    if (!this.processed) {
      this.processed = new Mesh(new BufferGeometry(), this.solid);
      this.processed.name = 'processed terrain';
      this.group.add(this.processed);
    }
    const geometry = this.processed.geometry;
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    geometry.setIndex(new BufferAttribute(faces, 1));
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
    if (this.processedWire) {
      this.processedWire.geometry.dispose();
      this.group.remove(this.processedWire);
    }
    const lines = new WireframeGeometry2(geometry);
    this.processedWire = new Wireframe(lines, this.wireMaterial);
    this.processedWire.name = 'processed terrain wire';
    this.processedWire.renderOrder = 1000;
    this.group.add(this.processedWire);
    this.processed.visible = !this.wireframe;
    this.processedWire.visible = this.wireframe;
  }

  private hideProcessed() {
    if (this.processed) this.processed.visible = false;
    if (this.processedWire) this.processedWire.visible = false;
  }

  private syncAllVisibility() {
    for (const chunk of this.chunks) this.syncChunkVisibility(chunk);
  }

  private ensureLoaded() {
    if (this.pending.length === 0 && !this.loading) return Promise.resolve();
    if (!this.loadTask) this.loadTask = this.loadPending().finally(() => { this.loadTask = null; });
    return this.loadTask;
  }

  private applyMaterials() {
    this.wireMaterial.color.setHex(this.cropped ? 0xf0c14d : 0x62f0cf);
    this.wireMaterial.linewidth = this.lineWidth;
    for (const chunk of this.chunks) this.syncChunkVisibility(chunk);
  }

  private syncChunkVisibility(chunk: Chunk) {
    if (this.processed?.visible || this.processedWire?.visible) {
      chunk.mesh.visible = false;
      if (chunk.wire) chunk.wire.visible = false;
      return;
    }
    chunk.mesh.visible = chunk.shown && (!this.wireframe || chunk.wire === null);
    if (chunk.wire) chunk.wire.visible = chunk.shown && this.wireframe;
  }

  private dropWire(chunk: Chunk) {
    if (!chunk.wire) return;
    chunk.wire.removeFromParent();
    chunk.wire.geometry.dispose();
    chunk.wire = null;
  }

  private rebuildWire(chunk: Chunk) {
    const lines = new WireframeGeometry2(chunk.geometry);
    if (chunk.wire) {
      chunk.wire.geometry.dispose();
      chunk.wire.geometry = lines;
    } else {
      chunk.wire = new Wireframe(lines, this.wireMaterial);
      chunk.wire.name = `${chunk.mesh.name} wire`;
      chunk.wire.renderOrder = 1000;
      this.group.add(chunk.wire);
    }
    chunk.wireVersion = chunk.geometryVersion;
  }

  private async ensureWires(doneStatus?: string) {
    const task = ++this.wireTask;
    const pending = this.chunks.filter(chunk => chunk.shown && chunk.wireVersion !== chunk.geometryVersion);
    for (const chunk of this.chunks) if (!chunk.shown) this.dropWire(chunk);
    for (let index = 0; index < pending.length; index++) {
      if (task !== this.wireTask || !this.wireframe) return;
      const chunk = pending[index];
      if (!chunk.shown || chunk.wireVersion === chunk.geometryVersion) continue;
      this.status.textContent = `Drawing wireframe ${index + 1}/${pending.length}…`;
      this.rebuildWire(chunk);
      this.syncChunkVisibility(chunk);
      if ((index & 1) === 1) await new Promise(resolve => setTimeout(resolve, 0));
    }
    if (doneStatus && task === this.wireTask) this.status.textContent = doneStatus;
  }

  private keptTriangles(chunk: Chunk, tube: ReturnType<typeof buildTube>, above: number) {
    const position = chunk.geometry.getAttribute('position');
    if (position.itemSize !== 3) throw new Error(`${chunk.mesh.name} positions are not xyz`);
    const positions = position.array;
    const index = chunk.originalIndex ? chunk.originalIndex.array.subarray(0, chunk.originalIndex.count) : null;
    return trianglesInTube(tube, positions, index, above);
  }

  private showTriangles(chunk: Chunk, ids: Uint32Array, triangleCount: number) {
    if (ids.length === 0) {
      chunk.shown = false;
      chunk.geometryVersion++;
      this.syncChunkVisibility(chunk);
      return;
    }
    chunk.shown = true;
    if (ids.length === triangleCount) {
      if (chunk.geometry.index !== chunk.originalIndex) {
        chunk.geometry.setIndex(chunk.originalIndex);
        chunk.geometry.computeBoundingSphere();
        chunk.geometryVersion++;
      }
      this.syncChunkVisibility(chunk);
      return;
    }
    const source = chunk.originalIndex?.array;
    const next = new Uint32Array(ids.length * 3);
    for (let i = 0; i < ids.length; i++) {
      const triangle = ids[i] * 3;
      const write = i * 3;
      if (source) {
        next[write] = source[triangle];
        next[write + 1] = source[triangle + 1];
        next[write + 2] = source[triangle + 2];
      } else {
        next[write] = triangle;
        next[write + 1] = triangle + 1;
        next[write + 2] = triangle + 2;
      }
    }
    chunk.geometry.setIndex(new BufferAttribute(next, 1));
    chunk.geometry.computeBoundingSphere();
    chunk.geometryVersion++;
    this.syncChunkVisibility(chunk);
  }

  private async loadPending() {
    if (this.loading) return;
    this.loading = true;
    const failures: string[] = [];
    try {
      while (this.group.visible && this.pending.length) {
        const batch = this.pending.splice(0, 3);
        await Promise.all(batch.map(async url => {
          try {
            const geometry = await this.loader.loadAsync(url);
            geometry.applyMatrix4(this.worldFromSource);
            geometry.computeVertexNormals();
            geometry.computeBoundingBox();
            geometry.computeBoundingSphere();
            const mesh = new Mesh(geometry, this.solid);
            mesh.name = url.split('/').pop()!;
            mesh.visible = !this.wireframe;
            this.group.add(mesh);
            this.chunks.push({
              mesh, geometry, originalIndex: geometry.index, wire: null, shown: true, geometryVersion: 1, wireVersion: 0,
            });
            this.loaded++;
          } catch (error) { console.error('Mesh load failed', url, error); failures.push(url); }
        }));
        if (this.group.visible && !this.cropped) this.status.textContent = `Meshes ${this.loaded}/${this.total} loaded…`;
      }
      this.pending.push(...failures);
      if (this.cropped) return;
      if (this.group.visible) {
        this.status.textContent = failures.length
          ? `${this.loaded}/${this.total} meshes · ${failures.length} failed; toggle off/on to retry.`
          : this.total ? `${this.loaded}/${this.total} meshes loaded.` : 'No supporting PLY meshes found.';
      } else this.status.textContent = `Meshes hidden · ${this.loaded} cached.`;
    } catch (error) {
      this.status.textContent = `Meshes unavailable: ${error instanceof Error ? error.message : String(error)}. Toggle off/on to retry.`;
    } finally { this.loading = false; }
  }
}

function vertexKey(x: number, y: number, z: number) {
  const scale = 1e4;
  return `${Math.round(x * scale)},${Math.round(y * scale)},${Math.round(z * scale)}`;
}
