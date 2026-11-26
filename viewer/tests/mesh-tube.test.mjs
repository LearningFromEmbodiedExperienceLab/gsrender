import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

const source = await readFile(new URL('../src/meshTube.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
const {
  aabbHitsTube, buildTube, decimatePolyline, segmentIntersectsAabb, trianglesInTube, tubeDistanceSq, viewerPointToMeshLocal,
} = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('viewer Y-up maps back to mesh-local Z-up', () => {
  assert.deepEqual(viewerPointToMeshLocal([1, 2, 3]), [1, -3, 2]);
});

test('decimate keeps corners at least spacing apart and the final sample', () => {
  const points = [];
  for (let i = 0; i <= 10; i++) points.push([i * 0.1, 0, 0]);
  points.push([1, 2, 0]);
  const kept = decimatePolyline(points, 0.5);
  assert.equal(kept[0][0], 0);
  assert.deepEqual(kept.at(-1), [1, 2, 0]);
  for (let i = 1; i < kept.length - 1; i++) {
    const dx = kept[i][0] - kept[i - 1][0];
    const dy = kept[i][1] - kept[i - 1][1];
    assert.ok(dx * dx + dy * dy >= 0.25 - 1e-9);
  }
});

test('a point inside the radius but above the path is rejected', () => {
  const tube = buildTube([[0, 0, 0], [10, 0, 0]], 2);
  const positions = [
    5, 0, 0.1, 5.2, 0, 0.1, 5, 0.2, 0.1,
    5, 0, 1.5, 5.2, 0, 1.5, 5, 0.2, 1.5,
  ];
  assert.deepEqual([...trianglesInTube(tube, positions, null, 0.2)], [0]);
});

test('a point beside the middle of a long segment is inside the tube', () => {
  const tube = buildTube([[0, 0, 0], [20, 0, 0]], 1);
  assert.ok(tubeDistanceSq(tube, 10, 0.4, 0) <= 1);
  assert.ok(tubeDistanceSq(tube, 10, 2, 0) > 1);
  assert.equal(tubeDistanceSq(tube, 10, 5, 0), Infinity);
});

test('segment overlap rejects a box clear of the expanded path', () => {
  assert.equal(segmentIntersectsAabb([0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]), true);
  assert.equal(segmentIntersectsAabb([0, 5, 0], [1, 5, 0], [0, 0, 0], [1, 1, 1]), false);
  const tube = buildTube([[0, 0, 0], [10, 0, 0]], 2);
  assert.equal(aabbHitsTube(tube, [4, -0.5, -0.5], [6, 0.5, 0.5]), true);
  assert.equal(aabbHitsTube(tube, [4, 20, -0.5], [6, 21, 0.5]), false);
});

test('only triangles with every vertex inside the tube are kept', () => {
  const tube = buildTube([[0, 0, 0], [20, 0, 0]], 1);
  const positions = [
    10, 0.2, 0, 10.2, 0.2, 0, 10, 0.2, 0.2,
    10, 3, 0, 10.2, 3, 0, 10, 3, 0.2,
    10, 0.2, 0, 10.2, 0.2, 0, 10, 3, 0,
  ];
  const indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  assert.deepEqual([...trianglesInTube(tube, positions, indices)], [0]);
  assert.deepEqual([...trianglesInTube(tube, positions.slice(0, 9), null)], [0]);
});
